"""
EEG Acquisition Service

Responsible for connecting to various EEG devices and streaming raw EEG data
to the preprocessing service via Redis Streams.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

import numpy as np
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaProducer
from kafka.errors import KafkaError
import structlog

from core.device_manager import DeviceManager
from core.eeg_device import EEGDevice
from models.eeg_data import EEGData, EEGStream
from models.device import DeviceInfo, DeviceStatus
from utils.logger import get_logger

logger = get_logger(__name__)

# Global variables
device_manager: DeviceManager
redis_client: redis.Redis
kafka_producer: KafkaProducer
active_connections: List[WebSocket] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global device_manager, redis_client, kafka_producer

    logger.info("Starting EEG Acquisition Service")

    # Initialize Redis connection
    try:
        redis_client = redis.from_url("redis://redis:6379", decode_responses=True)
        await redis_client.ping()
        logger.info("Connected to Redis")
    except Exception as e:
        logger.error(f"Failed to connect to Redis: {e}")
        raise

    # Initialize Kafka producer
    try:
        kafka_producer = KafkaProducer(
            bootstrap_servers=['kafka:9092'],
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None
        )
        logger.info("Connected to Kafka")
    except Exception as e:
        logger.error(f"Failed to connect to Kafka: {e}")
        raise

    # Initialize device manager
    device_manager = DeviceManager(redis_client, kafka_producer)

    yield

    # Cleanup
    logger.info("Shutting down EEG Acquisition Service")
    await device_manager.disconnect_all()
    await redis_client.close()
    kafka_producer.close()


# Initialize FastAPI app
app = FastAPI(
    title="EEG Acquisition Service",
    description="Service for acquiring EEG data from various devices",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Redis connection
        await redis_client.ping()

        # Check Kafka connection
        kafka_producer.send("test", key="health_check", value={"timestamp": datetime.now().isoformat()})

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "redis": "connected",
                "kafka": "connected"
            },
            "active_devices": len(device_manager.connected_devices)
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {e}")


@app.post("/devices/connect", response_model=DeviceInfo)
async def connect_device(device_request: Dict[str, Any]):
    """
    Connect to an EEG device

    Expected device_request format:
    {
        "device_type": "muse" | "emotiv" | "openbci",
        "connection_type": "bluetooth" | "usb" | "network",
        "device_id": "device_identifier",
        "config": {
            "sampling_rate": 250,
            "channels": ["Fp1", "Fp2", ...]
        }
    }
    """
    try:
        device_type = device_request.get("device_type")
        connection_type = device_request.get("connection_type")
        device_id = device_request.get("device_id")
        config = device_request.get("config", {})

        if not all([device_type, connection_type, device_id]):
            raise HTTPException(
                status_code=400,
                detail="Missing required fields: device_type, connection_type, device_id"
            )

        device_info = await device_manager.connect_device(
            device_type=device_type,
            connection_type=connection_type,
            device_id=device_id,
            config=config
        )

        logger.info(f"Connected to device: {device_info.device_id}")
        return device_info

    except Exception as e:
        logger.error(f"Failed to connect device: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to connect device: {e}")


@app.get("/devices", response_model=List[DeviceInfo])
async def list_devices():
    """List all connected devices"""
    try:
        devices = []
        for device_id, device in device_manager.connected_devices.items():
            devices.append(DeviceInfo(
                device_id=device.device_id,
                device_type=device.device_type,
                device_name=device.device_name,
                status=device.status,
                connection_type=device.connection_type,
                channel_count=len(device.channels),
                sampling_rate=device.sampling_rate,
                last_activity=device.last_activity
            ))
        return devices
    except Exception as e:
        logger.error(f"Failed to list devices: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list devices: {e}")


@app.get("/devices/{device_id}/status", response_model=DeviceStatus)
async def get_device_status(device_id: str):
    """Get status of a specific device"""
    try:
        if device_id not in device_manager.connected_devices:
            raise HTTPException(status_code=404, detail="Device not found")

        device = device_manager.connected_devices[device_id]
        return DeviceStatus(
            device_id=device.device_id,
            status=device.status,
            signal_quality=device.get_signal_quality(),
            last_activity=device.last_activity,
            error_message=device.error_message
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get device status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get device status: {e}")


@app.post("/devices/{device_id}/disconnect")
async def disconnect_device(device_id: str):
    """Disconnect a specific device"""
    try:
        if device_id not in device_manager.connected_devices:
            raise HTTPException(status_code=404, detail="Device not found")

        await device_manager.disconnect_device(device_id)
        logger.info(f"Disconnected device: {device_id}")

        return {"message": f"Device {device_id} disconnected successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to disconnect device: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to disconnect device: {e}")


@app.post("/stream/start")
async def start_streaming(stream_request: Dict[str, Any]):
    """
    Start streaming EEG data

    Expected stream_request format:
    {
        "device_id": "device_identifier",
        "stream_config": {
            "buffer_size": 1000,
            "send_to_preprocessing": true,
            "websocket_broadcast": true
        }
    }
    """
    try:
        device_id = stream_request.get("device_id")
        stream_config = stream_request.get("stream_config", {})

        if not device_id:
            raise HTTPException(status_code=400, detail="device_id is required")

        if device_id not in device_manager.connected_devices:
            raise HTTPException(status_code=404, detail="Device not found")

        success = await device_manager.start_streaming(device_id, stream_config)

        if success:
            logger.info(f"Started streaming from device: {device_id}")
            return {"message": f"Streaming started from device {device_id}"}
        else:
            raise HTTPException(status_code=400, detail="Failed to start streaming")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to start streaming: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start streaming: {e}")


@app.post("/stream/stop")
async def stop_streaming(stream_request: Dict[str, Any]):
    """Stop streaming EEG data from a device"""
    try:
        device_id = stream_request.get("device_id")

        if not device_id:
            raise HTTPException(status_code=400, detail="device_id is required")

        if device_id not in device_manager.connected_devices:
            raise HTTPException(status_code=404, detail="Device not found")

        success = await device_manager.stop_streaming(device_id)

        if success:
            logger.info(f"Stopped streaming from device: {device_id}")
            return {"message": f"Streaming stopped from device {device_id}"}
        else:
            raise HTTPException(status_code=400, detail="Failed to stop streaming")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to stop streaming: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to stop streaming: {e}")


@app.websocket("/ws/stream/{device_id}")
async def websocket_stream(websocket: WebSocket, device_id: str):
    """WebSocket endpoint for real-time EEG data streaming"""
    await websocket.accept()
    active_connections.append(websocket)

    try:
        if device_id not in device_manager.connected_devices:
            await websocket.send_json({"error": "Device not found"})
            return

        device = device_manager.connected_devices[device_id]
        device.add_websocket_client(websocket)

        logger.info(f"WebSocket client connected for device: {device_id}")

        # Keep connection alive
        while True:
            try:
                # Send ping every 30 seconds
                await asyncio.sleep(30)
                await websocket.send_json({"type": "ping", "timestamp": datetime.now().isoformat()})
            except Exception:
                break

    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected for device: {device_id}")
    finally:
        active_connections.remove(websocket)
        if device_id in device_manager.connected_devices:
            device_manager.connected_devices[device_id].remove_websocket_client(websocket)


@app.get("/metrics")
async def get_metrics():
    """Get service metrics for monitoring"""
    try:
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "active_devices": len(device_manager.connected_devices),
            "streaming_devices": len([
                d for d in device_manager.connected_devices.values()
                if d.status == "streaming"
            ]),
            "websocket_connections": len(active_connections),
            "total_samples_streamed": device_manager.total_samples_streamed,
            "redis_info": await redis_client.info(),
        }
        return metrics
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get metrics: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)