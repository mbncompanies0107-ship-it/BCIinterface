"""
EEG feature extraction models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class EEGFeatures(BaseModel):
    """Extracted EEG features"""
    window_id: str = Field(..., description="Unique window identifier")
    timestamp: datetime = Field(..., description="Feature extraction timestamp")
    device_id: str = Field(..., description="Device identifier")
    channel_names: List[str] = Field(..., description="Channel names")
    sampling_rate: int = Field(..., description="Sampling rate in Hz")

    # Frequency domain features
    band_power: Optional[Dict[str, List[float]]] = Field(None, description="Band power per channel")
    relative_band_power: Optional[Dict[str, List[float]]] = Field(None, description="Relative band power")

    # Time domain features
    hjorth_parameters: Optional[Dict[str, List[float]]] = Field(None, description="Hjorth parameters")
    statistical_features: Optional[Dict[str, List[float]]] = Field(None, description="Statistical features")

    # Connectivity features
    connectivity_matrix: Optional[List[List[float]]] = Field(None, description="Channel connectivity")

    # Metadata
    frequency_bands: Optional[Dict[str, tuple]] = Field(None, description="Frequency band definitions")
    feature_extraction_time_ms: Optional[float] = Field(None, description="Feature extraction time")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class BandPowerFeatures(BaseModel):
    """Band power features for a single channel"""
    delta_power: float = Field(..., description="Delta band power (0.5-4 Hz)")
    theta_power: float = Field(..., description="Theta band power (4-8 Hz)")
    alpha_power: float = Field(..., description="Alpha band power (8-13 Hz)")
    beta_power: float = Field(..., description="Beta band power (13-30 Hz)")
    gamma_power: float = Field(..., description="Gamma band power (30-45 Hz)")
    total_power: float = Field(..., description="Total power")


class HjorthFeatures(BaseModel):
    """Hjorth parameters for a single channel"""
    activity: float = Field(..., description="Signal variance (activity)")
    mobility: float = Field(..., description="Mean frequency (mobility)")
    complexity: float = Field(..., description="Frequency change (complexity)")


class StatisticalFeatures(BaseModel):
    """Statistical features for a single channel"""
    mean: float = Field(..., description="Mean value")
    std: float = Field(..., description="Standard deviation")
    variance: float = Field(..., description="Variance")
    skewness: float = Field(..., description="Skewness")
    kurtosis: float = Field(..., description="Kurtosis")
    rms: float = Field(..., description="Root mean square")
    peak_to_peak: float = Field(..., description="Peak-to-peak amplitude")
    zero_crossings: int = Field(..., description="Number of zero crossings")


class ConnectivityFeatures(BaseModel):
    """Connectivity features between channels"""
    coherence_matrix: List[List[float]] = Field(..., description="Coherence matrix")
    average_connectivity: float = Field(..., description="Average connectivity")
    strongest_connections: List[Dict[str, Any]] = Field(..., description="Strongest connections")


class FeatureExtractionConfig(BaseModel):
    """Configuration for feature extraction"""
    extract_band_power: bool = Field(True, description="Extract band power features")
    extract_hjorth: bool = Field(True, description="Extract Hjorth parameters")
    extract_statistical: bool = Field(True, description="Extract statistical features")
    extract_connectivity: bool = Field(True, description="Extract connectivity features")
    frequency_bands: Dict[str, tuple] = Field(
        default={
            "delta": (0.5, 4),
            "theta": (4, 8),
            "alpha": (8, 13),
            "beta": (13, 30),
            "gamma": (30, 45)
        },
        description="Frequency band definitions"
    )


class FeatureQualityMetrics(BaseModel):
    """Quality metrics for extracted features"""
    signal_to_noise_ratio: float = Field(..., description="Signal-to-noise ratio")
    artifact_contamination: float = Field(..., description="Artifact contamination level")
    feature_reliability: float = Field(..., description="Feature reliability score")
    quality_flags: Dict[str, bool] = Field(..., description="Quality flags")


class FeatureSummary(BaseModel):
    """Summary of extracted features for a window"""
    window_id: str = Field(..., description="Window identifier")
    total_features: int = Field(..., description="Total number of features extracted")
    dominant_frequency_band: str = Field(..., description="Dominant frequency band")
    overall_arousal: float = Field(..., description="Overall arousal level")
    asymmetry_index: float = Field(..., description="Hemispheric asymmetry index")
    complexity_score: float = Field(..., description="Signal complexity score")
    quality_metrics: FeatureQualityMetrics = Field(..., description="Quality metrics")