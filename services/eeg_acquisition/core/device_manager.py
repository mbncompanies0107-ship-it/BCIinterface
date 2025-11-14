"""
Device Manager

Manages connections to multiple EEG devices and coordinates data streaming.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any

import redis.asyncio as redis
from kafka import KafkaProducer
from kafka.errors import KafkaError

from core.eeg_device import EEGDevice, MockEEGDevice, MuseEEGDevice, DeviceType, ConnectionType
from models.device import DeviceInfo
from utils.logger import get_logger

logger = get_logger(__name__)


class DeviceManager:
    """Manages multiple EEG devices and their data streams"""

    def __init__(self, redis_client: redis.Redis, kafka_producer: KafkaProducer):
        self.redis_client = redis_client
        self.kafka_producer = kafka_producer
        self.connected_devices: Dict[str, EEGDevice] = {}
        self.total_samples_streamed = 0

        # Device factory mapping
        self.device_factory = {
            DeviceType.MUSE: self._create_muse_device,
            DeviceType.EMOTIV: self._create_emotiv_device,
            DeviceType.OPENBCI: self._create_openbci_device,
            DeviceType.CUSTOM: self._create_mock_device,
        }

    async def connect_device(
        self,
        device_type: str,
        connection_type: str,
        device_id: str,
        config: Dict[str, Any]
    ) -> DeviceInfo:
        """Connect to a new EEG device"""
        try:
            # Check if device already connected
            if device_id in self.connected_devices:
                raise ValueError(f"Device {device_id} is already connected")

            # Create device instance
            device = await self._create_device(device_type, connection_type, device_id, config)

            # Connect to device
            success = await device.connect()
            if not success:
                raise ValueError(f"Failed to connect to device {device_id}")

            # Store device
            self.connected_devices[device_id] = device

            # Create device info
            device_info = DeviceInfo(
                device_id=device.device_id,
                device_type=device.device_type.value,
                device_name=device.device_name,
                status=device.status,
                connection_type=device.connection_type.value,
                channel_count=device.channel_count,
                sampling_rate=device.sampling_rate,
                last_activity=device.last_activity
            )

            # Store device info in Redis for persistence
            await self._store_device_info(device_info)

            logger.info(f"Successfully connected to device: {device_id}")
            return device_info

        except Exception as e:
            logger.error(f"Failed to connect device {device_id}: {e}")
            raise

    async def disconnect_device(self, device_id: str) -> bool:
        """Disconnect a specific device"""
        try:
            if device_id not in self.connected_devices:
                logger.warning(f"Device {device_id} not found in connected devices")
                return False

            device = self.connected_devices[device_id]
            success = await device.disconnect()

            if success:
                # Remove from connected devices
                del self.connected_devices[device_id]

                # Remove from Redis
                await self.redis_client.delete(f"device:{device_id}")

                logger.info(f"Successfully disconnected device: {device_id}")
                return True
            else:
                logger.error(f"Failed to disconnect device: {device_id}")
                return False

        except Exception as e:
            logger.error(f"Error disconnecting device {device_id}: {e}")
            return False

    async def disconnect_all(self) -> int:
        """Disconnect all connected devices"""
        disconnected_count = 0
        device_ids = list(self.connected_devices.keys())

        for device_id in device_ids:
            if await self.disconnect_device(device_id):
                disconnected_count += 1

        logger.info(f"Disconnected {disconnected_count} devices")
        return disconnected_count

    async def start_streaming(self, device_id: str, stream_config: Dict[str, Any]) -> bool:
        """Start streaming data from a device"""
        try:
            if device_id not in self.connected_devices:
                raise ValueError(f"Device {device_id} not found")

            device = self.connected_devices[device_id]

            # Setup streaming callbacks
            if stream_config.get("send_to_preprocessing", True):
                device.add_data_callback(self._send_to_preprocessing)

            if stream_config.get("websocket_broadcast", True):
                device.add_data_callback(self._send_to_websocket)

            # Start streaming
            success = await device.start_streaming()
            if success:
                logger.info(f"Started streaming from device: {device_id}")

            return success

        except Exception as e:
            logger.error(f"Failed to start streaming from device {device_id}: {e}")
            return False

    async def stop_streaming(self, device_id: str) -> bool:
        """Stop streaming data from a device"""
        try:
            if device_id not in self.connected_devices:
                raise ValueError(f"Device {device_id} not found")

            device = self.connected_devices[device_id]
            success = await device.stop_streaming()

            if success:
                logger.info(f"Stopped streaming from device: {device_id}")

            return success

        except Exception as e:
            logger.error(f"Failed to stop streaming from device {device_id}: {e}")
            return False

    async def _create_device(
        self,
        device_type: str,
        connection_type: str,
        device_id: str,
        config: Dict[str, Any]
    ) -> EEGDevice:
        """Create device instance based on type"""
        try:
            device_type_enum = DeviceType(device_type.lower())
            creator = self.device_factory.get(device_type_enum)

            if not creator:
                raise ValueError(f"Unsupported device type: {device_type}")

            return await creator(device_id, connection_type, config)

        except ValueError as e:
            # Fallback to mock device for unsupported types
            logger.warning(f"Creating mock device for unsupported type {device_type}: {e}")
            return await self._create_mock_device(device_id, connection_type, config)

    async def _create_mock_device(
        self,
        device_id: str,
        connection_type: str,
        config: Dict[str, Any]
    ) -> MockEEGDevice:
        """Create mock EEG device"""
        device_name = config.get("device_name", f"Mock Device {device_id}")
        return MockEEGDevice(device_id, device_name)

    async def _create_muse_device(
        self,
        device_id: str,
        connection_type: str,
        config: Dict[str, Any]
    ) -> MuseEEGDevice:
        """Create Muse EEG device"""
        device_name = config.get("device_name", f"Muse Device {device_id}")
        return MuseEEGDevice(device_id, device_name)

    async def _create_emotiv_device(
        self,
        device_id: str,
        connection_type: str,
        config: Dict[str, Any]
    ) -> EEGDevice:
        """Create Emotiv EEG device (placeholder)"""
        # For now, return mock device
        logger.warning("Emotiv device support not yet implemented, using mock device")
        return await self._create_mock_device(device_id, connection_type, config)

    async def _create_openbci_device(
        self,
        device_id: str,
        connection_type: str,
        config: Dict[str, Any]
    ) -> EEGDevice:
        """Create OpenBCI EEG device (placeholder)"""
        # For now, return mock device
        logger.warning("OpenBCI device support not yet implemented, using mock device")
        return await self._create_mock_device(device_id, connection_type, config)

    async def _store_device_info(self, device_info: DeviceInfo):
        """Store device information in Redis"""
        try:
            device_data = {
                "device_id": device_info.device_id,
                "device_type": device_info.device_type,
                "device_name": device_info.device_name,
                "status": device_info.status,
                "connection_type": device_info.connection_type,
                "channel_count": device_info.channel_count,
                "sampling_rate": device_info.sampling_rate,
                "last_activity": device_info.last_activity.isoformat() if device_info.last_activity else None,
                "stored_at": datetime.now().isoformat()
            }

            await self.redis_client.setex(
                f"device:{device_info.device_id}",
                3600,  # 1 hour TTL
                json.dumps(device_data)
            )

        except Exception as e:
            logger.error(f"Failed to store device info in Redis: {e}")

    async def _send_to_preprocessing(self, data):
        """Send EEG data to preprocessing service via Kafka"""
        try:
            # Prepare message for preprocessing service
            message = {
                "timestamp": data["timestamp"],
                "device_id": data["device_id"],
                "channels": data["channels"],
                "sampling_rate": data["sampling_rate"],
                "data": data["data"].tolist() if hasattr(data["data"], "tolist") else data["data"],
                "metadata": {
                    "source": "eeg_acquisition",
                    "processing_stage": "raw"
                }
            }

            # Send to Kafka topic
            future = self.kafka_producer.send(
                "eeg_raw_data",
                key=data["device_id"],
                value=message
            )

            # Block for a short time to ensure message is sent
            record_metadata = future.get(timeout=1.0)

            self.total_samples_streamed += 1

            if self.total_samples_streamed % 1000 == 0:  # Log every 1000 samples
                logger.info(f"Sent {self.total_samples_streamed} samples to preprocessing service")

        except KafkaError as e:
            logger.error(f"Failed to send data to Kafka: {e}")
        except Exception as e:
            logger.error(f"Error in preprocessing callback: {e}")

    async def _send_to_websocket(self, data):
        """Send data to WebSocket clients (handled by device itself)"""
        # This is handled by the device's send_to_websocket_clients method
        pass

    async def get_device_statistics(self) -> Dict[str, Any]:
        """Get statistics about all connected devices"""
        try:
            stats = {
                "total_devices": len(self.connected_devices),
                "streaming_devices": 0,
                "total_samples_streamed": self.total_samples_streamed,
                "devices": []
            }

            for device_id, device in self.connected_devices.items():
                device_stats = {
                    "device_id": device.device_id,
                    "device_type": device.device_type.value,
                    "status": device.status,
                    "is_streaming": device.is_streaming,
                    "total_samples": device.total_samples,
                    "signal_quality": device.get_signal_quality(),
                    "last_activity": device.last_activity.isoformat() if device.last_activity else None
                }

                stats["devices"].append(device_stats)

                if device.is_streaming:
                    stats["streaming_devices"] += 1

            return stats

        except Exception as e:
            logger.error(f"Error getting device statistics: {e}")
            return {}