"""
EEG data models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import numpy as np


class EEGData(BaseModel):
    """Raw EEG data sample"""
    timestamp: datetime = Field(..., description="Timestamp of data acquisition")
    device_id: str = Field(..., description="Device identifier")
    channels: List[str] = Field(..., description="List of channel names")
    sampling_rate: int = Field(..., description="Sampling rate in Hz")
    data: List[float] = Field(..., description="EEG data values")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EEGStream(BaseModel):
    """EEG stream metadata"""
    stream_id: str = Field(..., description="Unique stream identifier")
    device_id: str = Field(..., description="Device identifier")
    start_time: datetime = Field(..., description="Stream start time")
    end_time: Optional[datetime] = Field(None, description="Stream end time")
    status: str = Field(..., description="Stream status")
    total_samples: int = Field(0, description="Total samples collected")
    sampling_rate: int = Field(..., description="Sampling rate in Hz")
    channels: List[str] = Field(..., description="Channel names")
    config: Optional[Dict[str, Any]] = Field(None, description="Stream configuration")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class SignalQuality(BaseModel):
    """Signal quality metrics"""
    channel: str = Field(..., description="Channel name")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Quality score (0-1)")
    snr_db: Optional[float] = Field(None, description="Signal-to-noise ratio in dB")
    noise_level: Optional[float] = Field(None, description="Noise level estimate")
    artifact_detected: bool = Field(False, description="Artifact detection flag")
    last_updated: datetime = Field(..., description="Last quality update timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EEGWindow(BaseModel):
    """EEG data window for processing"""
    window_id: str = Field(..., description="Unique window identifier")
    timestamp: datetime = Field(..., description="Window start timestamp")
    device_id: str = Field(..., description="Device identifier")
    duration_seconds: float = Field(..., description="Window duration in seconds")
    sampling_rate: int = Field(..., description="Sampling rate in Hz")
    channels: List[str] = Field(..., description="Channel names")
    data: List[List[float]] = Field(..., description="EEG data matrix [channels x samples]")
    artifact_flags: Optional[Dict[str, bool]] = Field(None, description="Artifact detection flags")
    signal_quality: Optional[Dict[str, float]] = Field(None, description="Signal quality per channel")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ProcessingMetadata(BaseModel):
    """Metadata for processed EEG data"""
    processing_stage: str = Field(..., description="Processing stage identifier")
    processing_timestamp: datetime = Field(..., description="Processing timestamp")
    processor_id: str = Field(..., description="Processor identifier")
    processing_parameters: Optional[Dict[str, Any]] = Field(None, description="Processing parameters")
    quality_metrics: Optional[Dict[str, float]] = Field(None, description="Quality metrics")
    latency_ms: Optional[float] = Field(None, description="Processing latency in milliseconds")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class DeviceStatistics(BaseModel):
    """Device statistics"""
    device_id: str = Field(..., description="Device identifier")
    total_samples: int = Field(0, description="Total samples collected")
    streaming_duration_seconds: float = Field(0.0, description="Total streaming duration")
    average_signal_quality: float = Field(0.0, description="Average signal quality")
    artifact_rate: float = Field(0.0, description="Artifact detection rate")
    last_activity: Optional[datetime] = Field(None, description="Last activity timestamp")
    uptime_percentage: float = Field(0.0, description="Device uptime percentage")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }