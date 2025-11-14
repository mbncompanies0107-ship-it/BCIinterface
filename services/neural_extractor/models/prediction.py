"""
Emotion prediction and neural embedding models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class EmotionPrediction(BaseModel):
    """Emotion classification prediction"""
    window_id: str = Field(..., description="Window identifier")
    timestamp: datetime = Field(..., description="Prediction timestamp")
    device_id: str = Field(..., description="Device identifier")
    predicted_emotion: str = Field(..., description="Predicted emotion class")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    class_probabilities: Dict[str, float] = Field(..., description="Probabilities for all classes")
    model_version: str = Field(..., description="Model version used")
    inference_time_ms: Optional[float] = Field(None, description="Inference time in milliseconds")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class NeuralEmbedding(BaseModel):
    """Neural embedding representation"""
    window_id: str = Field(..., description="Window identifier")
    timestamp: datetime = Field(..., description="Embedding timestamp")
    device_id: str = Field(..., description="Device identifier")
    embedding_vector: List[float] = Field(..., description="128-dimensional embedding vector")
    embedding_dimension: int = Field(..., description="Embedding dimension")
    model_version: str = Field(..., description="Model version used")
    embedding_quality: Optional[float] = Field(None, description="Embedding quality score")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EmotionClass(BaseModel):
    """Emotion class definition"""
    class_name: str = Field(..., description="Emotion class name")
    description: str = Field(..., description="Emotion description")
    valence: float = Field(..., ge=-1.0, le=1.0, description="Valence dimension")
    arousal: float = Field(..., ge=-1.0, le=1.0, description="Arousal dimension")
    dominance: float = Field(..., ge=-1.0, le=1.0, description="Dominance dimension")
    typical_patterns: List[str] = Field(default_factory=list, description="Typical EEG patterns")


class PredictionConfidence(BaseModel):
    """Confidence metrics for prediction"""
    overall_confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence")
    class_confidence: Dict[str, float] = Field(..., description="Confidence per class")
    entropy: float = Field(..., description="Prediction entropy")
    uncertainty_score: float = Field(..., description="Uncertainty score")
    confidence_factors: Dict[str, float] = Field(default_factory=dict, description="Factors affecting confidence")


class PredictionHistory(BaseModel):
    """Historical predictions for a device"""
    device_id: str = Field(..., description="Device identifier")
    predictions: List[EmotionPrediction] = Field(..., description="List of predictions")
    time_window: Dict[str, datetime] = Field(..., description="Time window for predictions")
    emotion_distribution: Dict[str, int] = Field(..., description="Emotion class distribution")
    average_confidence: float = Field(..., description="Average confidence score")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class EmotionTransition(BaseModel):
    """Emotion state transition"""
    from_emotion: str = Field(..., description="Previous emotion")
    to_emotion: str = Field(..., description="New emotion")
    transition_probability: float = Field(..., ge=0.0, le=1.0, description="Transition probability")
    time_to_transition: Optional[float] = Field(None, description="Time to transition in seconds")
    trigger_context: Optional[Dict[str, Any]] = Field(None, description="Context triggering transition")


class ModelPerformance(BaseModel):
    """Model performance metrics"""
    model_version: str = Field(..., description="Model version")
    accuracy: float = Field(..., ge=0.0, le=1.0, description="Overall accuracy")
    precision: Dict[str, float] = Field(..., description="Precision per class")
    recall: Dict[str, float] = Field(..., description="Recall per class")
    f1_score: Dict[str, float] = Field(..., description="F1 score per class")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix")
    inference_time_stats: Dict[str, float] = Field(..., description="Inference time statistics")
    calibration_quality: Optional[float] = Field(None, description="Calibration quality score")