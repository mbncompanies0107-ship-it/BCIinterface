"""
EEG window and processing result models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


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


class ProcessingResult(BaseModel):
    """Result of EEG preprocessing"""
    window_id: str = Field(..., description="Unique window identifier")
    device_id: str = Field(..., description="Device identifier")
    timestamp: datetime = Field(..., description="Processing timestamp")
    processing_status: str = Field(..., description="Processing status")
    eeg_data: EEGWindow = Field(..., description="Processed EEG data")
    features: Optional['EEGFeatures'] = Field(None, description="Extracted features")
    artifact_flags: Dict[str, bool] = Field(default_factory=dict, description="Artifact flags")
    signal_quality: Dict[str, float] = Field(default_factory=dict, description="Signal quality")
    processing_latency_ms: float = Field(..., description="Processing latency in milliseconds")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ProcessingConfig(BaseModel):
    """Configuration for preprocessing"""
    notch_freq: float = Field(50.0, description="Notch filter frequency")
    bandpass_low: float = Field(0.5, description="Bandpass low frequency")
    bandpass_high: float = Field(45.0, description="Bandpass high frequency")
    artifact_removal_enabled: bool = Field(True, description="Enable artifact removal")
    feature_extraction_enabled: bool = Field(True, description="Enable feature extraction")
    window_length_seconds: float = Field(2.0, description="Window length in seconds")
    overlap_ratio: float = Field(0.5, description="Window overlap ratio")


class ProcessingStats(BaseModel):
    """Processing statistics"""
    total_windows_processed: int = Field(0, description="Total windows processed")
    artifact_detection_rate: float = Field(0.0, description="Artifact detection rate")
    average_processing_time_ms: float = Field(0.0, description="Average processing time")
    last_processing_time: Optional[datetime] = Field(None, description="Last processing timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }