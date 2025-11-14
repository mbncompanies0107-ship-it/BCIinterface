"""
Inference request and result models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

from models.prediction import EmotionPrediction, NeuralEmbedding


class InferenceRequest(BaseModel):
    """Request for emotion inference"""
    request_id: str = Field(..., description="Unique request identifier")
    window_id: str = Field(..., description="EEG window identifier")
    device_id: str = Field(..., description="Device identifier")
    features: Dict[str, Any] = Field(..., description="Extracted EEG features")
    timestamp: datetime = Field(..., description="Request timestamp")
    request_type: Literal["emotion_classification", "feature_extraction", "both"] = Field(
        "emotion_classification", description="Type of inference requested"
    )
    priority: Literal["low", "normal", "high", "urgent"] = Field("normal", description="Request priority")
    timeout_ms: Optional[int] = Field(5000, description="Request timeout in milliseconds")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class InferenceResult(BaseModel):
    """Result of emotion inference"""
    request_id: str = Field(..., description="Request identifier")
    window_id: str = Field(..., description="Window identifier")
    device_id: str = Field(..., description="Device identifier")
    timestamp: datetime = Field(..., description="Result timestamp")
    emotion_prediction: Optional[EmotionPrediction] = Field(None, description="Emotion prediction")
    neural_embedding: Optional[NeuralEmbedding] = Field(None, description="Neural embedding")
    processing_latency_ms: float = Field(..., description="Processing latency in milliseconds")
    model_version: str = Field(..., description="Model version used")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    error: Optional[str] = Field(None, description="Error message if inference failed")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class BatchInferenceRequest(BaseModel):
    """Request for batch inference"""
    batch_id: str = Field(..., description="Batch identifier")
    requests: List[InferenceRequest] = Field(..., description="List of inference requests")
    batch_size: int = Field(..., description="Batch size")
    max_latency_ms: Optional[int] = Field(10000, description="Maximum batch latency")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Batch metadata")


class BatchInferenceResult(BaseModel):
    """Result of batch inference"""
    batch_id: str = Field(..., description="Batch identifier")
    results: List[InferenceResult] = Field(..., description="List of inference results")
    total_processing_time_ms: float = Field(..., description="Total batch processing time")
    average_latency_ms: float = Field(..., description="Average latency per request")
    success_count: int = Field(..., description="Number of successful inferences")
    failure_count: int = Field(..., description="Number of failed inferences")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Batch metadata")


class InferenceStatistics(BaseModel):
    """Inference processing statistics"""
    total_requests: int = Field(0, description="Total inference requests")
    successful_requests: int = Field(0, description="Successful requests")
    failed_requests: int = Field(0, description="Failed requests")
    average_latency_ms: float = Field(0.0, description="Average latency")
    requests_per_second: float = Field(0.0, description="Requests per second")
    queue_size: int = Field(0, description="Current queue size")
    last_request_time: Optional[datetime] = Field(None, description="Last request time")
    uptime_seconds: float = Field(0.0, description="Service uptime in seconds")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class InferenceConfig(BaseModel):
    """Configuration for inference engine"""
    max_concurrent_inferences: int = Field(50, description="Maximum concurrent inferences")
    batch_processing: bool = Field(True, description="Enable batch processing")
    batch_size: int = Field(10, description="Batch size for processing")
    batch_timeout_ms: int = Field(100, description="Batch timeout in milliseconds")
    cache_enabled: bool = Field(True, description="Enable result caching")
    cache_ttl_seconds: int = Field(3600, description="Cache TTL in seconds")
    retry_attempts: int = Field(3, description="Number of retry attempts")
    timeout_ms: int = Field(5000, description="Default timeout in milliseconds")


class ModelInfo(BaseModel):
    """Model information"""
    model_name: str = Field(..., description="Model name")
    model_version: str = Field(..., description="Model version")
    model_type: str = Field(..., description="Model type")
    architecture: Dict[str, Any] = Field(..., description="Model architecture details")
    input_shape: List[int] = Field(..., description="Input shape")
    output_shapes: Dict[str, List[int]] = Field(..., description="Output shapes")
    parameters: Dict[str, int] = Field(..., description="Parameter counts")
    training_info: Optional[Dict[str, Any]] = Field(None, description="Training information")
    performance_metrics: Optional[Dict[str, float]] = Field(None, description="Performance metrics")
    created_at: Optional[datetime] = Field(None, description="Model creation time")
    last_updated: Optional[datetime] = Field(None, description="Last update time")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class InferenceHealth(BaseModel):
    """Health status of inference service"""
    status: Literal["healthy", "degraded", "unhealthy"] = Field(..., description="Service health status")
    timestamp: datetime = Field(..., description="Health check timestamp")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    gpu_available: bool = Field(..., description="GPU availability")
    memory_usage_mb: float = Field(..., description="Memory usage in MB")
    cpu_usage_percent: float = Field(..., description="CPU usage percentage")
    queue_length: int = Field(..., description="Current queue length")
    recent_errors: List[str] = Field(default_factory=list, description="Recent errors")
    uptime_seconds: float = Field(..., description="Service uptime")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }