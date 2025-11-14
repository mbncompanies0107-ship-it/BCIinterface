"""
Reasoning request and result models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ReasoningRequest(BaseModel):
    """Request for symbolic reasoning"""
    request_id: str = Field(..., description="Unique request identifier")
    inference_id: str = Field(..., description="Neural inference identifier")
    window_id: str = Field(..., description="EEG window identifier")
    device_id: str = Field(..., description="Device identifier")
    neural_prediction: Dict[str, Any] = Field(..., description="Neural network prediction")
    neural_embedding: Dict[str, Any] = Field(..., description="Neural embedding")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Neural confidence score")
    timestamp: datetime = Field(..., description="Request timestamp")
    context: Dict[str, Any] = Field(default_factory=dict, description="Contextual information")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ReasoningResult(BaseModel):
    """Result of symbolic reasoning"""
    request_id: str = Field(..., description="Request identifier")
    inference_id: str = Field(..., description="Inference identifier")
    window_id: str = Field(..., description="Window identifier")
    device_id: str = Field(..., description="Device identifier")
    timestamp: datetime = Field(..., description="Result timestamp")
    final_emotion_state: str = Field(..., description="Final emotion classification")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Final confidence score")
    explanation: Optional['EmotionExplanation'] = Field(None, description="Emotion explanation")
    contextual_factors: Dict[str, Any] = Field(..., description="Contextual factors considered")
    rule_activations: List['RuleActivation'] = Field(..., description="Activated rules")
    reasoning_latency_ms: float = Field(..., description="Reasoning latency in milliseconds")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EmotionExplanation(BaseModel):
    """Explanation for emotion classification"""
    window_id: str = Field(..., description="Window identifier")
    timestamp: datetime = Field(..., description="Explanation timestamp")
    device_id: str = Field(..., description="Device identifier")
    final_emotion: str = Field(..., description="Final emotion classification")
    explanation_text: str = Field(..., description="Human-readable explanation")
    reasoning_steps: List[str] = Field(..., description="Step-by-step reasoning")
    confidence_factors: Dict[str, float] = Field(..., description="Factors affecting confidence")
    rule_ids: List[str] = Field(..., description="IDs of contributing rules")
    neural_contribution: Optional[float] = Field(None, description="Neural model contribution")
    symbolic_contribution: Optional[float] = Field(None, description="Symbolic reasoning contribution")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ContextualFactors(BaseModel):
    """Contextual factors influencing reasoning"""
    time_of_day: str = Field(..., description="Time of day")
    day_of_week: str = Field(..., description="Day of week")
    session_duration: str = Field(..., description="Session duration")
    has_baseline: bool = Field(..., description="Whether user baseline exists")
    baseline_emotion: Optional[str] = Field(None, description="User baseline emotion")
    device_type: str = Field(..., description="Device type")
    environment: str = Field(..., description="Environmental context")
    recent_emotions: List[str] = Field(default_factory=list, description="Recent emotion history")
    transition_detected: bool = Field(False, description="Whether emotion transition detected")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if isinstance(v, datetime) else v
        }


class ReasoningStatistics(BaseModel):
    """Reasoning engine statistics"""
    total_reasoning_requests: int = Field(0, description="Total requests processed")
    successful_reasonings: int = Field(0, description="Successful reasonings")
    average_latency_ms: float = Field(0.0, description="Average latency")
    rules_activated_per_request: float = Field(0.0, description="Average rules activated")
    neural_agreement_rate: float = Field(0.0, description="Rate of agreement with neural prediction")
    symbolic_adjustment_rate: float = Field(0.0, description="Rate of symbolic adjustments")
    explanation_generation_rate: float = Field(0.0, description="Rate of explanation generation")
    most_common_emotions: Dict[str, int] = Field(default_factory=dict, description="Most common emotions")
    rule_usage_statistics: Dict[str, int] = Field(default_factory=dict, description="Rule usage statistics")
    last_reasoning_time: Optional[datetime] = Field(None, description="Last reasoning timestamp")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class ReasoningConfig(BaseModel):
    """Configuration for reasoning engine"""
    max_rules_per_request: int = Field(10, description="Maximum rules to evaluate per request")
    confidence_threshold: float = Field(0.6, description="Minimum confidence threshold")
    enable_historical_context: bool = Field(True, description="Enable historical context")
    enable_explanation_generation: bool = Field(True, description="Enable explanation generation")
    reasoning_timeout_ms: int = Field(1000, description="Reasoning timeout in milliseconds")
    context_weight: float = Field(0.3, description="Weight of contextual factors")
    neural_weight: float = Field(0.7, description="Weight of neural prediction")
    cache_ttl_seconds: int = Field(300, description="Cache TTL in seconds")


class ReasoningTrace(BaseModel):
    """Detailed trace of reasoning process"""
    request_id: str = Field(..., description="Request identifier")
    start_time: datetime = Field(..., description="Reasoning start time")
    end_time: datetime = Field(..., description="Reasoning end time")
    input_features: Dict[str, Any] = Field(..., description="Input features")
    context_analyzed: Dict[str, Any] = Field(..., description="Context analyzed")
    rules_evaluated: List[str] = Field(..., description="Rules that were evaluated")
    rules_activated: List[str] = Field(..., description="Rules that were activated")
    intermediate_results: List[Dict[str, Any]] = Field(default_factory=list, description="Intermediate results")
    final_decision_path: List[str] = Field(..., description="Final decision path")
    performance_metrics: Dict[str, float] = Field(..., description="Performance metrics")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }