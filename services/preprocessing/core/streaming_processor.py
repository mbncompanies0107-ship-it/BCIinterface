"""
Streaming Processor

Handles real-time processing of EEG data streams.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import deque

import numpy as np
import redis.asyncio as redis
from kafka import KafkaProducer
from kafka.errors import KafkaError

from core.preprocessor import EEGPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)


class StreamingProcessor:
    """Handles real-time streaming processing of EEG data"""

    def __init__(self, preprocessor: EEGPreprocessor, redis_client: redis.Redis):
        self.preprocessor = preprocessor
        self.redis_client = redis_client
        self.is_running = False
        self.processing_task = None

        # Streaming buffers for each device
        self.device_buffers = {}

        # Statistics
        self.stats = {
            "total_processed": 0,
            "processing_rate": 0.0,
            "average_latency": 0.0,
            "last_activity": None
        }

        # Configuration
        self.config = {
            "buffer_size": 1000,  # samples
            "batch_size": 10,     # windows per batch
            "processing_interval": 0.1,  # seconds
            "max_concurrent_devices": 10
        }

    async def start(self):
        """Start the streaming processor"""
        try:
            self.is_running = True
            self.processing_task = asyncio.create_task(self._processing_loop())
            logger.info("Streaming processor started")
        except Exception as e:
            logger.error(f"Failed to start streaming processor: {e}")
            raise

    async def stop(self):
        """Stop the streaming processor"""
        try:
            self.is_running = False
            if self.processing_task:
                self.processing_task.cancel()
                try:
                    await self.processing_task
                except asyncio.CancelledError:
                    pass
            logger.info("Streaming processor stopped")
        except Exception as e:
            logger.error(f"Error stopping streaming processor: {e}")

    async def _processing_loop(self):
        """Main processing loop"""
        logger.info("Starting streaming processing loop")

        while self.is_running:
            try:
                start_time = time.time()

                # Process data for all active devices
                await self._process_all_devices()

                # Update statistics
                processing_time = time.time() - start_time
                await self._update_stats(processing_time)

                # Sleep for processing interval
                await asyncio.sleep(self.config["processing_interval"])

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                await asyncio.sleep(1)  # Wait before retrying

    async def _process_all_devices(self):
        """Process buffered data for all devices"""
        try:
            # Get list of active devices from Redis
            device_keys = await self.redis_client.keys("device_stream:*")

            for device_key in device_keys:
                device_id = device_key.replace("device_stream:", "")

                # Process data for this device
                await self._process_device_data(device_id)

        except Exception as e:
            logger.error(f"Error processing all devices: {e}")

    async def _process_device_data(self, device_id: str):
        """Process buffered data for a specific device"""
        try:
            # Initialize buffer for new device
            if device_id not in self.device_buffers:
                self.device_buffers[device_id] = {
                    "buffer": deque(maxlen=self.config["buffer_size"]),
                    "last_processed": None
                }

            device_buffer = self.device_buffers[device_id]

            # Get new data from Redis
            new_data = await self.redis_client.lrange(f"device_stream:{device_id}", 0, -1)

            if new_data:
                # Add new data to buffer
                for data_str in new_data:
                    try:
                        data = eval(data_str)  # Parse data (in production, use proper JSON)
                        device_buffer["buffer"].append(data)
                    except Exception as e:
                        logger.warning(f"Error parsing data for device {device_id}: {e}")

                # Clear processed data from Redis
                await self.redis_client.delete(f"device_stream:{device_id}")

            # Process buffer if enough data accumulated
            if len(device_buffer["buffer"]) >= self.config["batch_size"]:
                await self._process_batch(device_id, list(device_buffer["buffer"]))
                device_buffer["buffer"].clear()

        except Exception as e:
            logger.error(f"Error processing device data for {device_id}: {e}")

    async def _process_batch(self, device_id: str, batch_data: List[Dict[str, Any]]):
        """Process a batch of EEG data"""
        try:
            for data in batch_data:
                # Convert data to EEGWindow format
                eeg_window = await self._data_to_window(data, device_id)

                if eeg_window:
                    # Process the window
                    result = await self.preprocessor.process_window(eeg_window)

                    # Send result to neural extractor
                    await self._send_to_neural_extractor(result)

                    self.stats["total_processed"] += 1

        except Exception as e:
            logger.error(f"Error processing batch for device {device_id}: {e}")

    async def _data_to_window(self, data: Dict[str, Any], device_id: str) -> Optional[Any]:
        """Convert raw data to EEGWindow format"""
        try:
            # This would create an EEGWindow object
            # For now, return the data as-is
            return data

        except Exception as e:
            logger.error(f"Error converting data to window: {e}")
            return None

    async def _send_to_neural_extractor(self, result):
        """Send processed result to neural extractor via Kafka"""
        try:
            # In a full implementation, this would use KafkaProducer
            # For now, just log the result
            logger.debug(f"Sending result to neural extractor: {result.window_id}")

        except Exception as e:
            logger.error(f"Error sending to neural extractor: {e}")

    async def _update_stats(self, processing_time: float):
        """Update processing statistics"""
        try:
            self.stats["last_activity"] = datetime.now()

            # Update average latency
            if self.stats["total_processed"] > 0:
                self.stats["average_latency"] = (
                    self.stats["average_latency"] * 0.9 + processing_time * 0.1
                )

            # Calculate processing rate (windows per second)
            self.stats["processing_rate"] = self.config["batch_size"] / max(processing_time, 0.001)

        except Exception as e:
            logger.error(f"Error updating stats: {e}")

    async def get_status(self) -> Dict[str, Any]:
        """Get streaming processor status"""
        return {
            "is_running": self.is_running,
            "active_devices": len(self.device_buffers),
            "statistics": self.stats,
            "configuration": self.config
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics"""
        device_metrics = {}
        for device_id, buffer_info in self.device_buffers.items():
            device_metrics[device_id] = {
                "buffer_size": len(buffer_info["buffer"]),
                "last_processed": buffer_info["last_processed"]
            }

        return {
            "status": await self.get_status(),
            "device_metrics": device_metrics
        }