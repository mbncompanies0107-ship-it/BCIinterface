"""
Signal Preprocessing Service

Responsible for cleaning and preparing EEG signals for neural processing.
Implements filtering, artifact removal, segmentation, and feature extraction.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

import numpy as np
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaConsumer, KafkaError
import structlog

from core.preprocessor import EEGPreprocessor
from core.streaming_processor import StreamingProcessor
from models.eeg_window import EEGWindow, ProcessingResult
from models.features import EEGFeatures
from utils.logger import get_logger

logger = get_logger(__name__)

# Global variables
preprocessor: EEGPreprocessor
streaming_processor: StreamingProcessor
redis_client: redis.Redis
kafka_consumer: KafkaConsumer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global preprocessor, streaming_processor, redis_client, kafka_consumer

    logger.info("Starting Signal Preprocessing Service")

    # Initialize Redis connection
    try:
        redis_client = redis.from_url("redis://redis:6379", decode_responses=True)
        await redis_client.ping()
        logger.info("Connected to Redis")
    except Exception as e:
        logger.error(f"Failed to connect to Redis: {e}")
        raise

    # Initialize EEG preprocessor
    try:
        preprocessor = EEGPreprocessor()
        await preprocessor.initialize()
        logger.info("EEG Preprocessor initialized")
    except Exception as e:
        logger.error(f"Failed to initialize preprocessor: {e}")
        raise

    # Initialize streaming processor
    try:
        streaming_processor = StreamingProcessor(preprocessor, redis_client)
        await streaming_processor.start()
        logger.info("Streaming processor started")
    except Exception as e:
        logger.error(f"Failed to start streaming processor: {e}")
        raise

    # Initialize Kafka consumer
    try:
        kafka_consumer = KafkaConsumer(
            'eeg_raw_data',
            'eeg_processed_data',
            bootstrap_servers=['kafka:9092'],
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            key_deserializer=lambda k: k.decode('utf-8') if k else None,
            group_id='preprocessing_service',
            auto_offset_reset='latest',
            enable_auto_commit=True
        )

        # Start Kafka consumption in background
        asyncio.create_task(consume_kafka_messages())
        logger.info("Kafka consumer initialized")

    except Exception as e:
        logger.error(f"Failed to initialize Kafka consumer: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down Signal Preprocessing Service")
    await streaming_processor.stop()
    kafka_consumer.close()
    await redis_client.close()


# Initialize FastAPI app
app = FastAPI(
    title="Signal Preprocessing Service",
    description="Service for preprocessing EEG signals with filtering and artifact removal",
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


async def consume_kafka_messages():
    """Consume messages from Kafka topics"""
    logger.info("Starting Kafka message consumption")

    while True:
        try:
            # Poll for messages
            message_batch = kafka_consumer.poll(timeout_ms=1000)

            for topic_partition, messages in message_batch.items():
                for message in messages:
                    try:
                        if message.topic == "eeg_raw_data":
                            await process_raw_eeg_data(message.value)
                        elif message.topic == "eeg_processed_data":
                            await handle_processed_data_feedback(message.value)

                    except Exception as e:
                        logger.error(f"Error processing Kafka message: {e}")

            # Commit offsets
            kafka_consumer.commit_async()

        except Exception as e:
            logger.error(f"Error in Kafka consumer: {e}")
            await asyncio.sleep(5)  # Wait before retrying


async def process_raw_eeg_data(data: Dict[str, Any]):
    """Process raw EEG data from Kafka"""
    try:
        # Convert to EEGWindow object
        eeg_window = EEGWindow(
            window_id=str(uuid.uuid4()),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            device_id=data["device_id"],
            duration_seconds=len(data["data"]) / (len(data["channels"]) * data["sampling_rate"]),
            sampling_rate=data["sampling_rate"],
            channels=data["channels"],
            data=np.array(data["data"]).reshape(len(data["channels"]), -1).tolist()
        )

        # Process the window
        result = await preprocessor.process_window(eeg_window)

        # Store result in Redis for neural extractor
        await store_processing_result(result)

        logger.debug(f"Processed EEG window {result.window_id} from device {data['device_id']}")

    except Exception as e:
        logger.error(f"Error processing raw EEG data: {e}")


async def store_processing_result(result: ProcessingResult):
    """Store processing result in Redis"""
    try:
        result_data = {
            "window_id": result.window_id,
            "device_id": result.device_id,
            "timestamp": result.timestamp.isoformat(),
            "processing_status": result.processing_status,
            "eeg_data": result.eeg_data.dict(),
            "features": result.features.dict() if result.features else None,
            "artifact_flags": result.artifact_flags,
            "signal_quality": result.signal_quality,
            "processing_latency_ms": result.processing_latency_ms,
            "metadata": result.metadata
        }

        # Store in Redis with TTL (24 hours)
        await redis_client.setex(
            f"processed:{result.window_id}",
            86400,
            json.dumps(result_data, default=str)
        )

        # Also add to device-specific stream
        await redis_client.lpush(
            f"device_stream:{result.device_id}",
            json.dumps(result_data, default=str)
        )

        # Keep only last 1000 windows per device
        await redis_client.ltrim(f"device_stream:{result.device_id}", 0, 999)

    except Exception as e:
        logger.error(f"Error storing processing result: {e}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Redis connection
        await redis_client.ping()

        # Check preprocessor status
        preprocessor_status = await preprocessor.get_status()

        # Check streaming processor
        streaming_status = await streaming_processor.get_status()

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "redis": "connected",
                "preprocessor": preprocessor_status,
                "streaming_processor": streaming_status
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {e}")


@app.post("/process/window", response_model=ProcessingResult)
async def process_eeg_window(window_data: Dict[str, Any]):
    """
    Process a single EEG window

    Expected window_data format:
    {
        "device_id": "device_identifier",
        "timestamp": "2025-01-14T10:30:00.123Z",
        "duration_seconds": 2.0,
        "sampling_rate": 250,
        "channels": ["Fp1", "Fp2", ...],
        "data": [[16][500]] // channels x samples
    }
    """
    try:
        # Create EEGWindow object
        eeg_window = EEGWindow(
            window_id=str(uuid.uuid4()),
            timestamp=datetime.fromisoformat(window_data["timestamp"]),
            device_id=window_data["device_id"],
            duration_seconds=window_data["duration_seconds"],
            sampling_rate=window_data["sampling_rate"],
            channels=window_data["channels"],
            data=window_data["data"]
        )

        # Process the window
        result = await preprocessor.process_window(eeg_window)

        # Store result
        await store_processing_result(result)

        logger.info(f"Processed window {result.window_id} from device {window_data['device_id']}")
        return result

    except Exception as e:
        logger.error(f"Failed to process EEG window: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process EEG window: {e}")


@app.get("/devices/{device_id}/latest")
async def get_latest_processed_data(device_id: str, limit: int = 10):
    """Get latest processed data for a device"""
    try:
        # Get latest windows from Redis
        windows = await redis_client.lrange(f"device_stream:{device_id}", 0, limit - 1)

        results = []
        for window_str in windows:
            window_data = json.loads(window_str)
            results.append(window_data)

        return {
            "device_id": device_id,
            "count": len(results),
            "windows": results
        }

    except Exception as e:
        logger.error(f"Failed to get latest processed data: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get latest processed data: {e}")


@app.get("/windows/{window_id}")
async def get_processing_result(window_id: str):
    """Get processing result for a specific window"""
    try:
        result_str = await redis_client.get(f"processed:{window_id}")

        if not result_str:
            raise HTTPException(status_code=404, detail="Window not found")

        result_data = json.loads(result_str)
        return result_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get processing result: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get processing result: {e}")


@app.get("/features/{window_id}")
async def get_extracted_features(window_id: str):
    """Get extracted features for a specific window"""
    try:
        result_str = await redis_client.get(f"processed:{window_id}")

        if not result_str:
            raise HTTPException(status_code=404, detail="Window not found")

        result_data = json.loads(result_str)

        if "features" not in result_data or not result_data["features"]:
            raise HTTPException(status_code=404, detail="Features not available for this window")

        return result_data["features"]

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get extracted features: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get extracted features: {e}")


@app.post("/config/update")
async def update_preprocessing_config(config: Dict[str, Any]):
    """Update preprocessing configuration"""
    try:
        success = await preprocessor.update_config(config)

        if success:
            logger.info("Preprocessing configuration updated successfully")
            return {"message": "Configuration updated successfully"}
        else:
            raise HTTPException(status_code=400, detail="Failed to update configuration")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update configuration: {e}")


@app.get("/config")
async def get_preprocessing_config():
    """Get current preprocessing configuration"""
    try:
        config = await preprocessor.get_config()
        return config
    except Exception as e:
        logger.error(f"Failed to get configuration: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get configuration: {e}")


@app.get("/metrics")
async def get_metrics():
    """Get service metrics for monitoring"""
    try:
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "preprocessor": await preprocessor.get_metrics(),
            "streaming_processor": await streaming_processor.get_metrics(),
            "redis_info": await redis_client.info(),
        }
        return metrics
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get metrics: {e}")


@app.post("/test/process")
async def test_processing(test_data: Dict[str, Any]):
    """Test processing with sample data"""
    try:
        # Generate test data if not provided
        if "data" not in test_data:
            test_data = {
                "device_id": "test_device",
                "timestamp": datetime.now().isoformat(),
                "duration_seconds": 2.0,
                "sampling_rate": 250,
                "channels": [
                    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
                    "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6"
                ],
                "data": np.random.randn(16, 500).tolist()
            }

        # Process the test data
        result = await process_eeg_window(test_data)

        return {
            "test_result": "success",
            "window_id": result.window_id,
            "processing_status": result.processing_status,
            "artifacts_detected": result.artifact_flags,
            "signal_quality": result.signal_quality,
            "features_extracted": result.features is not None,
            "processing_latency_ms": result.processing_latency_ms
        }

    except Exception as e:
        logger.error(f"Test processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Test processing failed: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)