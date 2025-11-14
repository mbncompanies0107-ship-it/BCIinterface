"""
Symbolic reasoning rule models
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field


class Rule(BaseModel):
    """Symbolic reasoning rule"""
    rule_id: str = Field(..., description="Unique rule identifier")
    name: str = Field(..., description="Rule name")
    description: str = Field(..., description="Rule description")
    conditions: Dict[str, Any] = Field(..., description="Rule conditions")
    conclusion: str = Field(..., description="Rule conclusion")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Rule confidence")
    explanation: Optional[str] = Field(None, description="Rule explanation")
    priority: int = Field(1, description="Rule priority (higher = more important)")
    created_at: datetime = Field(..., description="Rule creation timestamp")
    updated_at: datetime = Field(..., description="Rule update timestamp")
    is_active: bool = Field(True, description="Whether rule is active")
    tags: List[str] = Field(default_factory=list, description="Rule tags")
    author: Optional[str] = Field(None, description="Rule author")
    version: str = Field("1.0", description="Rule version")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RuleActivation(BaseModel):
    """Rule activation instance"""
    rule_id: str = Field(..., description="Rule identifier")
    rule_name: str = Field(..., description="Rule name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Activation confidence")
    conditions_met: List[bool] = Field(..., description="Which conditions were met")
    conclusion: str = Field(..., description="Rule conclusion")
    explanation: Optional[str] = Field(None, description="Rule explanation")
    evaluation_timestamp: datetime = Field(..., description="When rule was evaluated")
    evidence: Dict[str, Any] = Field(..., description="Supporting evidence")
    context_factors: Dict[str, Any] = Field(default_factory=dict, description="Contextual factors")
    activation_strength: float = Field(1.0, description="Strength of activation")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RuleCondition(BaseModel):
    """Individual rule condition"""
    name: str = Field(..., description="Condition name")
    operator: str = Field(..., description="Comparison operator")
    value: Union[str, int, float, bool, List, Dict] = Field(..., description="Condition value")
    weight: float = Field(1.0, description="Condition weight")
    description: Optional[str] = Field(None, description="Condition description")


class RuleTemplate(BaseModel):
    """Template for creating rules"""
    template_id: str = Field(..., description="Template identifier")
    name: str = Field(..., description="Template name")
    description: str = Field(..., description="Template description")
    condition_schema: Dict[str, Any] = Field(..., description="Condition schema")
    conclusion_template: str = Field(..., description="Conclusion template")
    explanation_template: str = Field(..., description="Explanation template")
    default_confidence: float = Field(0.7, description="Default confidence")
    tags: List[str] = Field(default_factory=list, description="Template tags")


class RuleConflict(BaseModel):
    """Rule conflict information"""
    conflict_id: str = Field(..., description="Conflict identifier")
    conflicting_rules: List[str] = Field(..., description="Conflicting rule IDs")
    conflict_type: str = Field(..., description="Type of conflict")
    description: str = Field(..., description="Conflict description")
    resolution_strategy: Optional[str] = Field(None, description="Suggested resolution")
    detected_at: datetime = Field(..., description="When conflict was detected")
    status: str = Field("active", description="Conflict status")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RulePerformance(BaseModel):
    """Rule performance metrics"""
    rule_id: str = Field(..., description="Rule identifier")
    total_activations: int = Field(0, description="Total number of activations")
    successful_activations: int = Field(0, description="Successful activations")
    average_confidence: float = Field(0.0, description="Average activation confidence")
    usage_frequency: float = Field(0.0, description="Usage frequency")
    last_activated: Optional[datetime] = Field(None, description="Last activation time")
    accuracy_score: Optional[float] = Field(None, description="Rule accuracy score")
    context_effectiveness: Dict[str, float] = Field(default_factory=dict, description="Effectiveness by context")
    emotion_distribution: Dict[str, int] = Field(default_factory=dict, description="Emotion classification distribution")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat() if v else None
        }


class RuleValidation(BaseModel):
    """Rule validation result"""
    rule_id: str = Field(..., description="Rule identifier")
    validation_timestamp: datetime = Field(..., description="Validation timestamp")
    is_valid: bool = Field(..., description="Whether rule is valid")
    validation_errors: List[str] = Field(default_factory=list, description="Validation errors")
    validation_warnings: List[str] = Field(default_factory=list, description="Validation warnings")
    syntactic_valid: bool = Field(True, description="Syntactic validity")
    semantic_valid: bool = Field(True, description="Semantic validity")
    completeness_score: float = Field(1.0, description="Rule completeness score")
    consistency_score: float = Field(1.0, description="Rule consistency score")

    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class RuleCategory(BaseModel):
    """Rule categorization"""
    category_id: str = Field(..., description="Category identifier")
    name: str = Field(..., description="Category name")
    description: str = Field(..., description="Category description")
    parent_category: Optional[str] = Field(None, description="Parent category")
    rule_ids: List[str] = Field(default_factory=list, description="Rules in this category")
    color_code: Optional[str] = Field(None, description="Category color code")
    icon: Optional[str] = Field(None, description="Category icon")


class RuleEngineConfig(BaseModel):
    """Rule engine configuration"""
    max_concurrent_evaluations: int = Field(100, description="Maximum concurrent rule evaluations")
    cache_enabled: bool = Field(True, description="Enable rule caching")
    cache_ttl_seconds: int = Field(300, description="Cache TTL in seconds")
    conflict_resolution_strategy: str = Field("priority", description="Conflict resolution strategy")
    enable_learning: bool = Field(False, description="Enable rule learning")
    validation_enabled: bool = Field(True, description="Enable rule validation")
    performance_monitoring: bool = Field(True, description="Enable performance monitoring")
    log_level: str = Field("INFO", description="Logging level")