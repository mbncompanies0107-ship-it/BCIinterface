"""
EEG Device Base Class and Implementations

Provides abstract base class and concrete implementations for different EEG devices.
"""

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable
from enum import Enum

import numpy as np
from fastapi import WebSocket

from models.device import DeviceInfo, DeviceStatus
from models.eeg_data import EEGData
from utils.logger import get_logger

logger = get_logger(__name__)


class DeviceType(Enum):
    MUSE = "muse"
    EMOTIV = "emotiv"
    OPENBCI = "openbci"
    CUSTOM = "custom"


class ConnectionType(Enum):
    BLUETOOTH = "bluetooth"
    USB = "usb"
    NETWORK = "network"
    MOCK = "mock"


class EEGDevice(ABC):
    """Abstract base class for EEG devices"""

    def __init__(
        self,
        device_id: str,
        device_type: DeviceType,
        device_name: str,
        connection_type: ConnectionType,
        channels: List[str],
        sampling_rate: int = 250
    ):
        self.device_id = device_id
        self.device_type = device_type
        self.device_name = device_name
        self.connection_type = connection_type
        self.channels = channels
        self.sampling_rate = sampling_rate
        self.channel_count = len(channels)

        # Status tracking
        self.status = "disconnected"
        self.last_activity = None
        self.error_message = None
        self.connection_handle = None

        # Streaming state
        self.is_streaming = False
        self.streaming_task = None
        self.data_buffer = []
        self.websocket_clients = []

        # Signal quality metrics
        self.signal_quality = {channel: 1.0 for channel in channels}
        self.total_samples = 0

    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the device"""
        pass

    @abstractmethod
    async def disconnect(self) -> bool:
        """Disconnect from the device"""
        pass

    @abstractmethod
    async def start_streaming(self) -> bool:
        """Start streaming data from the device"""
        pass

    @abstractmethod
    async def stop_streaming(self) -> bool:
        """Stop streaming data from the device"""
        pass

    @abstractmethod
    async def read_data(self) -> Optional[np.ndarray]:
        """Read a single data sample from the device"""
        pass

    def add_websocket_client(self, websocket: WebSocket):
        """Add WebSocket client for real-time data streaming"""
        self.websocket_clients.append(websocket)

    def remove_websocket_client(self, websocket: WebSocket):
        """Remove WebSocket client"""
        if websocket in self.websocket_clients:
            self.websocket_clients.remove(websocket)

    async def send_to_websocket_clients(self, data: EEGData):
        """Send data to all connected WebSocket clients"""
        if not self.websocket_clients:
            return

        message = {
            "type": "eeg_data",
            "timestamp": data.timestamp.isoformat(),
            "device_id": self.device_id,
            "data": data.data.tolist() if isinstance(data.data, np.ndarray) else data.data,
            "channels": data.channels,
            "sampling_rate": data.sampling_rate,
            "signal_quality": self.signal_quality
        }

        # Send to all clients, remove disconnected ones
        disconnected_clients = []
        for client in self.websocket_clients:
            try:
                await client.send_json(message)
            except Exception as e:
                logger.warning(f"Failed to send data to WebSocket client: {e}")
                disconnected_clients.append(client)

        for client in disconnected_clients:
            self.remove_websocket_client(client)

    def get_signal_quality(self) -> Dict[str, float]:
        """Get current signal quality metrics"""
        return self.signal_quality.copy()

    def update_status(self, status: str, error_message: Optional[str] = None):
        """Update device status"""
        self.status = status
        self.last_activity = datetime.now()
        self.error_message = error_message

        if status == "error" and error_message:
            logger.error(f"Device {self.device_id} error: {error_message}")


class MockEEGDevice(EEGDevice):
    """Mock EEG device for testing and development"""

    def __init__(self, device_id: str, device_name: str = "Mock EEG Device"):
        # Standard 16-channel configuration
        channels = [
            "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
            "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6"
        ]
        super().__init__(
            device_id=device_id,
            device_type=DeviceType.CUSTOM,
            device_name=device_name,
            connection_type=ConnectionType.MOCK,
            channels=channels,
            sampling_rate=250
        )

        # Mock data generation parameters
        self.frequencies = {
            "delta": 2.0,    # 0.5-4 Hz
            "theta": 6.0,    # 4-8 Hz
            "alpha": 10.0,   # 8-13 Hz
            "beta": 20.0,    # 13-30 Hz
            "gamma": 40.0    # 30-45 Hz
        }
        self.noise_level = 0.1
        self.time_offset = 0

    async def connect(self) -> bool:
        """Connect to mock device (always succeeds)"""
        try:
            await asyncio.sleep(0.1)  # Simulate connection delay
            self.update_status("connected")
            logger.info(f"Connected to mock device: {self.device_id}")
            return True
        except Exception as e:
            self.update_status("error", str(e))
            return False

    async def disconnect(self) -> bool:
        """Disconnect from mock device"""
        try:
            if self.is_streaming:
                await self.stop_streaming()
            self.update_status("disconnected")
            logger.info(f"Disconnected from mock device: {self.device_id}")
            return True
        except Exception as e:
            self.update_status("error", str(e))
            return False

    async def start_streaming(self) -> bool:
        """Start streaming mock data"""
        if self.is_streaming:
            return True

        try:
            self.is_streaming = True
            self.streaming_task = asyncio.create_task(self._stream_data())
            self.update_status("streaming")
            logger.info(f"Started streaming from mock device: {self.device_id}")
            return True
        except Exception as e:
            self.update_status("error", str(e))
            return False

    async def stop_streaming(self) -> bool:
        """Stop streaming mock data"""
        if not self.is_streaming:
            return True

        try:
            self.is_streaming = False
            if self.streaming_task:
                self.streaming_task.cancel()
                try:
                    await self.streaming_task
                except asyncio.CancelledError:
                    pass
            self.update_status("connected")
            logger.info(f"Stopped streaming from mock device: {self.device_id}")
            return True
        except Exception as e:
            self.update_status("error", str(e))
            return False

    async def read_data(self) -> Optional[np.ndarray]:
        """Generate mock EEG data sample"""
        try:
            # Generate synthetic EEG data with realistic patterns
            t = self.time_offset + np.linspace(0, 1/self.sampling_rate, 1)

            # Create realistic EEG signal with multiple frequency components
            signal = np.zeros((self.channel_count, len(t)))

            for i, channel in enumerate(self.channels):
                # Base signal with different frequencies
                signal[i] = (
                    5 * np.sin(2 * np.pi * self.frequencies["delta"] * t) +    # Delta waves
                    3 * np.sin(2 * np.pi * self.frequencies["theta"] * t) +    # Theta waves
                    2 * np.sin(2 * np.pi * self.frequencies["alpha"] * t) +    # Alpha waves
                    1 * np.sin(2 * np.pi * self.frequencies["beta"] * t) +     # Beta waves
                    0.5 * np.sin(2 * np.pi * self.frequencies["gamma"] * t) +  # Gamma waves
                    # Channel-specific variations
                    np.sin(2 * np.pi * 0.5 * i * t) * 2
                )

                # Add noise
                signal[i] += np.random.normal(0, self.noise_level, len(t))

                # Simulate occasional artifacts
                if np.random.random() < 0.001:  # 0.1% chance of artifact
                    signal[i] += np.random.normal(0, 10, len(t))

            self.time_offset += 1/self.sampling_rate
            self.total_samples += 1

            # Update signal quality (simulate varying quality)
            for channel in self.channels:
                if np.random.random() < 0.01:  # 1% chance of quality change
                    self.signal_quality[channel] = np.clip(
                        self.signal_quality[channel] + np.random.normal(0, 0.1),
                        0.0, 1.0
                    )

            return signal.flatten()

        except Exception as e:
            logger.error(f"Error generating mock data: {e}")
            return None

    async def _stream_data(self):
        """Internal streaming task"""
        while self.is_streaming:
            try:
                # Read data
                data = await self.read_data()
                if data is not None:
                    # Create EEGData object
                    eeg_data = EEGData(
                        timestamp=datetime.now(),
                        device_id=self.device_id,
                        channels=self.channels,
                        sampling_rate=self.sampling_rate,
                        data=data
                    )

                    # Send to WebSocket clients
                    await self.send_to_websocket_clients(eeg_data)

                    # Store in buffer (keep last 1000 samples)
                    self.data_buffer.append(eeg_data)
                    if len(self.data_buffer) > 1000:
                        self.data_buffer.pop(0)

                # Stream at sampling rate
                await asyncio.sleep(1/self.sampling_rate)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in streaming task: {e}")
                self.update_status("error", str(e))
                break


class MuseEEGDevice(EEGDevice):
    """Muse EEG device implementation using BrainFlow"""

    def __init__(self, device_id: str, device_name: str = "Muse Headband"):
        # Muse typical channels (4 channels, but we'll map to 16 standard positions)
        channels = [
            "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4",
            "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6"
        ]
        super().__init__(
            device_id=device_id,
            device_type=DeviceType.MUSE,
            device_name=device_name,
            connection_type=ConnectionType.BLUETOOTH,
            channels=channels,
            sampling_rate=256  # Muse default sampling rate
        )

        # BrainFlow specific
        self.board_id = None
        self.brainflow_input_params = None

    async def connect(self) -> bool:
        """Connect to Muse device using BrainFlow"""
        try:
            # Import BrainFlow here to avoid dependency issues if not available
            from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds

            # Setup BrainFlow parameters
            self.brainflow_input_params = BrainFlowInputParams()
            self.brainflow_input_params.serial_port = self.device_id
            self.board_id = BoardIds.MUSE_2_BLED_BOARD.value

            # Initialize board
            self.board = BoardShim(self.board_id, self.brainflow_input_params)
            self.board.prepare_session()

            self.update_status("connected")
            logger.info(f"Connected to Muse device: {self.device_id}")
            return True

        except Exception as e:
            self.update_status("error", f"Failed to connect to Muse device: {e}")
            logger.error(f"Failed to connect to Muse device: {e}")
            return False

    async def disconnect(self) -> bool:
        """Disconnect from Muse device"""
        try:
            if self.is_streaming:
                await self.stop_streaming()

            if hasattr(self, 'board'):
                self.board.release_session()

            self.update_status("disconnected")
            logger.info(f"Disconnected from Muse device: {self.device_id}")
            return True

        except Exception as e:
            self.update_status("error", f"Failed to disconnect from Muse device: {e}")
            return False

    async def start_streaming(self) -> bool:
        """Start streaming from Muse device"""
        try:
            if not hasattr(self, 'board'):
                raise Exception("Device not connected")

            self.board.start_stream(4500)  # Buffer for 15 seconds of data
            self.is_streaming = True
            self.streaming_task = asyncio.create_task(self._stream_brainflow_data())
            self.update_status("streaming")
            logger.info(f"Started streaming from Muse device: {self.device_id}")
            return True

        except Exception as e:
            self.update_status("error", f"Failed to start streaming: {e}")
            return False

    async def stop_streaming(self) -> bool:
        """Stop streaming from Muse device"""
        try:
            self.is_streaming = False
            if self.streaming_task:
                self.streaming_task.cancel()
                try:
                    await self.streaming_task
                except asyncio.CancelledError:
                    pass

            if hasattr(self, 'board'):
                self.board.stop_stream()

            self.update_status("connected")
            logger.info(f"Stopped streaming from Muse device: {self.device_id}")
            return True

        except Exception as e:
            self.update_status("error", f"Failed to stop streaming: {e}")
            return False

    async def read_data(self) -> Optional[np.ndarray]:
        """Read data from Muse device"""
        try:
            if not hasattr(self, 'board') or not self.is_streaming:
                return None

            # Get data from BrainFlow
            data = self.board.get_current_board_data(1)  # Get 1 sample

            if data is not None and len(data) > 0:
                # Extract EEG channels (typically first 4 channels for Muse)
                eeg_channels = data[:4] if len(data) >= 4 else data

                # Map 4 Muse channels to 16 standard positions (interpolation/repetition)
                mapped_data = np.zeros(16)
                for i in range(4):
                    # Map each Muse channel to 4 standard positions
                    mapped_data[i*4:(i+1)*4] = eeg_channels[i]

                self.total_samples += 1
                return mapped_data

            return None

        except Exception as e:
            logger.error(f"Error reading data from Muse device: {e}")
            return None

    async def _stream_brainflow_data(self):
        """Internal streaming task for BrainFlow data"""
        while self.is_streaming:
            try:
                data = await self.read_data()
                if data is not None:
                    eeg_data = EEGData(
                        timestamp=datetime.now(),
                        device_id=self.device_id,
                        channels=self.channels,
                        sampling_rate=self.sampling_rate,
                        data=data
                    )

                    await self.send_to_websocket_clients(eeg_data)

                    self.data_buffer.append(eeg_data)
                    if len(self.data_buffer) > 1000:
                        self.data_buffer.pop(0)

                await asyncio.sleep(1/self.sampling_rate)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in Muse streaming task: {e}")
                self.update_status("error", str(e))
                break