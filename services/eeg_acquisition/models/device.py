"""
Device-related data models
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field
from enum import Enum


class DeviceType(str, Enum):
    MUSE = "muse"
    EMOTIV = "emotiv"
    OPENBCI = "openbci"
    CUSTOM = "custom"


class ConnectionType(str, Enum):
    BLUETOOTH = "bluetooth"
    USB = "usb"
    NETWORK = "network"
    MOCK = "mock"


class DeviceStatus(BaseModel):
    """Device status information"""
    device_id: str = Field(..., description="Unique device identifier")
    status: str = Field(..., description="Current device status")
    signal_quality: dict = Field(default_factory=dict, description="Signal quality per channel")
    last_activity: Optional[datetime] = Field(None, description="Last activity timestamp")
    error_message: Optional[str] = Field(None, description="Error message if status is error")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class DeviceInfo(BaseModel):
    """Device information"""
    device_id: str = Field(..., description="Unique device identifier")
    device_type: str = Field(..., description="Type of EEG device")
    device_name: str = Field(..., description="Human-readable device name")
    status: str = Field(..., description="Current device status")
    connection_type: str = Field(..., description="Type of connection")
    channel_count: int = Field(..., description="Number of EEG channels")
    sampling_rate: int = Field(..., description="Sampling rate in Hz")
    last_activity: Optional[datetime] = Field(None, description="Last activity timestamp")
    firmware_version: Optional[str] = Field(None, description="Firmware version")
    hardware_version: Optional[str] = Field(None, description="Hardware version")
    serial_number: Optional[str] = Field(None, description="Device serial number")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class DeviceConfig(BaseModel):
    """Device configuration"""
    sampling_rate: Optional[int] = Field(250, description="Sampling rate in Hz")
    channels: Optional[List[str]] = Field(None, description="List of channel names")
    gain: Optional[float] = Field(1.0, description="Signal gain multiplier")
    filter_enabled: Optional[bool] = Field(True, description="Enable hardware filtering")
    buffer_size: Optional[int] = Field(1000, description="Data buffer size")


class ConnectDeviceRequest(BaseModel):
    """Request to connect to a device"""
    device_type: DeviceType = Field(..., description="Type of device to connect")
    connection_type: ConnectionType = Field(..., description="Connection type")
    device_id: str = Field(..., description="Device identifier")
    device_name: Optional[str] = Field(None, description="Custom device name")
    config: Optional[DeviceConfig] = Field(None, description="Device configuration")


class DisconnectDeviceRequest(BaseModel):
    """Request to disconnect from a device"""
    device_id: str = Field(..., description="Device identifier to disconnect")


class StreamingConfig(BaseModel):
    """Streaming configuration"""
    buffer_size: int = Field(1000, description="Data buffer size")
    send_to_preprocessing: bool = Field(True, description="Send data to preprocessing service")
    websocket_broadcast: bool = Field(True, description="Broadcast to WebSocket clients")
    batch_size: int = Field(1, description="Number of samples per batch")
    batch_interval_ms: int = Field(4, description="Batch interval in milliseconds")


class StartStreamingRequest(BaseModel):
    """Request to start streaming"""
    device_id: str = Field(..., description="Device identifier")
    stream_config: Optional[StreamingConfig] = Field(None, description="Streaming configuration")


class StopStreamingRequest(BaseModel):
    """Request to stop streaming"""
    device_id: str = Field(..., description="Device identifier")