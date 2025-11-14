"""
Symbolic Reasoning Engine

Main engine that combines neural outputs with symbolic rules and knowledge graph
to produce explainable emotion classifications.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np

from core.knowledge_graph import KnowledgeGraphManager
from core.rule_engine import RuleEngine
from models.reasoning import ReasoningRequest, ReasoningResult, EmotionExplanation
from models.rules import RuleActivation
from utils.logger import get_logger

logger = get_logger(__name__)


class SymbolicReasoningEngine:
    """Main symbolic reasoning engine"""

    def __init__(
        self,
        knowledge_graph: KnowledgeGraphManager,
        rule_engine: RuleEngine,
        redis_client
    ):
        self.knowledge_graph = knowledge_graph
        self.rule_engine = rule_engine
        self.redis_client = redis_client
        self.is_running = False

        # Reasoning statistics
        self.stats = {
            "total_reasoning_requests": 0,
            "successful_reasonings": 0,
            "average_latency_ms": 0.0,
            "rules_activated_per_request": 0.0,
            "neural_agreement_rate": 0.0,
            "last_reasoning_time": None
        }

        # Configuration
        self.config = {
            "max_rules_per_request": 10,
            "confidence_threshold": 0.6,
            "enable_historical_context": True,
            "enable_explanation_generation": True,
            "reasoning_timeout_ms": 1000
        }

    async def start(self):
        """Start the reasoning engine"""
        try:
            self.is_running = True
            logger.info("Symbolic reasoning engine started")
        except Exception as e:
            logger.error(f"Failed to start reasoning engine: {e}")
            raise

    async def stop(self):
        """Stop the reasoning engine"""
        try:
            self.is_running = False
            logger.info("Symbolic reasoning engine stopped")
        except Exception as e:
            logger.error(f"Error stopping reasoning engine: {e}")

    async def process_reasoning(self, request: ReasoningRequest) -> ReasoningResult:
        """Process a reasoning request"""
        start_time = time.time()

        try:
            logger.debug(f"Processing reasoning request {request.request_id}")

            # Step 1: Extract features from neural prediction and embedding
            neural_features = await self._extract_neural_features(request)

            # Step 2: Gather contextual information
            context = await self._gather_contextual_information(request)

            # Step 3: Apply symbolic rules
            rule_activations = await self._apply_symbolic_rules(neural_features, context, request)

            # Step 4: Synthesize final emotion state
            final_emotion, confidence = await self._synthesize_emotion_state(
                request.neural_prediction, rule_activations, context
            )

            # Step 5: Generate explanation
            explanation = None
            if self.config["enable_explanation_generation"]:
                explanation = await self._generate_explanation(
                    final_emotion, rule_activations, context, request
                )

            # Step 6: Calculate reasoning latency
            reasoning_latency_ms = (time.time() - start_time) * 1000

            # Create result
            result = ReasoningResult(
                request_id=request.request_id,
                inference_id=request.inference_id,
                window_id=request.window_id,
                device_id=request.device_id,
                timestamp=datetime.now(),
                final_emotion_state=final_emotion,
                confidence=confidence,
                explanation=explanation,
                contextual_factors=context,
                rule_activations=rule_activations,
                reasoning_latency_ms=reasoning_latency_ms,
                metadata={
                    "neural_prediction": request.neural_prediction.get("predicted_emotion"),
                    "neural_confidence": request.confidence_score,
                    "symbolic_adjustment": await self._calculate_symbolic_adjustment(
                        request.neural_prediction, rule_activations
                    )
                }
            )

            # Update statistics
            await self._update_stats(reasoning_latency_ms, rule_activations, request)

            logger.debug(f"Reasoning completed for request {request.request_id}")
            return result

        except Exception as e:
            logger.error(f"Error processing reasoning request {request.request_id}: {e}")
            reasoning_latency_ms = (time.time() - start_time) * 1000

            # Return error result
            return ReasoningResult(
                request_id=request.request_id,
                inference_id=request.inference_id,
                window_id=request.window_id,
                device_id=request.device_id,
                timestamp=datetime.now(),
                final_emotion_state=request.neural_prediction.get("predicted_emotion", "unknown"),
                confidence=0.0,
                explanation=None,
                contextual_factors={},
                rule_activations=[],
                reasoning_latency_ms=reasoning_latency_ms,
                metadata={"error": str(e)}
            )

    async def _extract_neural_features(self, request: ReasoningRequest) -> Dict[str, Any]:
        """Extract features from neural prediction and embedding"""
        try:
            features = {}

            # Extract from neural prediction
            neural_pred = request.neural_prediction or {}
            features["predicted_emotion"] = neural_pred.get("predicted_emotion")
            features["class_probabilities"] = neural_pred.get("class_probabilities", {})
            features["neural_confidence"] = request.confidence_score

            # Extract from neural embedding
            embedding = request.neural_embedding or {}
            embedding_vector = embedding.get("embedding_vector", [])

            if embedding_vector:
                # Calculate embedding statistics
                features["embedding_mean"] = float(np.mean(embedding_vector))
                features["embedding_std"] = float(np.std(embedding_vector))
                features["embedding_max"] = float(np.max(embedding_vector))
                features["embedding_min"] = float(np.min(embedding_vector))

                # Calculate principal components (simplified)
                if len(embedding_vector) >= 5:
                    features["embedding_pc1"] = float(embedding_vector[0])
                    features["embedding_pc2"] = float(embedding_vector[1])
                    features["embedding_pc3"] = float(embedding_vector[2])

            # Extract frequency band features from class probabilities
            class_probs = features["class_probabilities"]
            if class_probs:
                # Map emotions to arousal/valence
                high_arousal_emotions = ["stressed_overwhelmed", "anxious_ruminating"]
                low_arousal_emotions = ["calm_focused", "fatigued_disengaged", "relaxed_mindful"]

                high_arousal_prob = sum(class_probs.get(e, 0) for e in high_arousal_emotions)
                low_arousal_prob = sum(class_probs.get(e, 0) for e in low_arousal_emotions)

                features["arousal_level"] = high_arousal_prob - low_arousal_prob
                features["certainty_level"] = max(class_probs.values()) if class_probs else 0.0

            return features

        except Exception as e:
            logger.error(f"Error extracting neural features: {e}")
            return {}

    async def _gather_contextual_information(self, request: ReasoningRequest) -> Dict[str, Any]:
        """Gather contextual information for reasoning"""
        try:
            context = {}

            # Time context
            current_time = datetime.now()
            context["time_of_day"] = self._get_time_of_day(current_time.hour)
            context["day_of_week"] = current_time.strftime("%A")
            context["is_weekend"] = current_time.weekday() >= 5

            # User context from request
            if hasattr(request, 'context') and request.context:
                context.update(request.context)

            # Session context
            context["session_duration"] = request.context.get("session_duration", "unknown")
            context["device_type"] = "eeg_headset"  # Default, could be enhanced

            # Historical context from Redis (if enabled)
            if self.config["enable_historical_context"]:
                historical_context = await self._get_historical_context(request.device_id)
                context.update(historical_context)

            # Environmental context (placeholder)
            context["environment"] = "lab_setting"  # Could be enhanced with sensors

            return context

        except Exception as e:
            logger.error(f"Error gathering contextual information: {e}")
            return {}

    async def _apply_symbolic_rules(
        self,
        neural_features: Dict[str, Any],
        context: Dict[str, Any],
        request: ReasoningRequest
    ) -> List[RuleActivation]:
        """Apply symbolic rules to the neural features and context"""
        try:
            rule_activations = []

            # Get applicable rules from rule engine
            applicable_rules = await self.rule_engine.get_applicable_rules(
                neural_features, context
            )

            # Evaluate each rule
            for rule in applicable_rules[:self.config["max_rules_per_request"]]:
                try:
                    activation = await self.rule_engine.evaluate_rule(
                        rule, neural_features, context
                    )
                    if activation:
                        rule_activations.append(activation)
                except Exception as e:
                    logger.warning(f"Error evaluating rule {rule.rule_id}: {e}")

            # Sort by confidence
            rule_activations.sort(key=lambda x: x.confidence, reverse=True)

            logger.debug(f"Activated {len(rule_activations)} rules for request {request.request_id}")
            return rule_activations

        except Exception as e:
            logger.error(f"Error applying symbolic rules: {e}")
            return []

    async def _synthesize_emotion_state(
        self,
        neural_prediction: Dict[str, Any],
        rule_activations: List[RuleActivation],
        context: Dict[str, Any]
    ) -> Tuple[str, float]:
        """Synthesize final emotion state from neural prediction and rule activations"""
        try:
            # Get neural prediction
            neural_emotion = neural_prediction.get("predicted_emotion", "unknown")
            neural_confidence = neural_prediction.get("confidence_score", 0.0)

            if not rule_activations:
                # No symbolic adjustments, return neural prediction
                return neural_emotion, neural_confidence

            # Analyze rule activations
            rule_suggestions = {}
            total_rule_weight = 0.0

            for activation in rule_activations:
                if activation.conclusion and "emotion" in activation.conclusion.lower():
                    suggested_emotion = activation.conclusion
                    weight = activation.confidence
                    rule_suggestions[suggested_emotion] = rule_suggestions.get(suggested_emotion, 0) + weight
                    total_rule_weight += weight

            if not rule_suggestions:
                # No emotion suggestions from rules
                return neural_emotion, neural_confidence

            # Combine neural and symbolic suggestions
            emotion_weights = {}

            # Add neural prediction weight
            emotion_weights[neural_emotion] = neural_confidence

            # Add rule-based suggestions
            for emotion, weight in rule_suggestions.items():
                normalized_weight = weight / max(total_rule_weight, 1.0)
                emotion_weights[emotion] = emotion_weights.get(emotion, 0) + normalized_weight * 0.7  # Rule weight factor

            # Select final emotion
            final_emotion = max(emotion_weights.keys(), key=lambda x: emotion_weights[x])
            final_confidence = min(emotion_weights[final_emotion], 1.0)

            # Apply confidence threshold
            if final_confidence < self.config["confidence_threshold"]:
                # Low confidence, possibly return neural prediction
                return neural_emotion, max(neural_confidence, final_confidence)

            return final_emotion, final_confidence

        except Exception as e:
            logger.error(f"Error synthesizing emotion state: {e}")
            return neural_prediction.get("predicted_emotion", "unknown"), 0.0

    async def _generate_explanation(
        self,
        final_emotion: str,
        rule_activations: List[RuleActivation],
        context: Dict[str, Any],
        request: ReasoningRequest
    ) -> Optional[EmotionExplanation]:
        """Generate explanation for the final emotion state"""
        try:
            if not rule_activations:
                return None

            # Find the most relevant rule
            primary_rule = max(rule_activations, key=lambda x: x.confidence)

            # Generate explanation components
            explanation_components = []

            # Primary explanation from rule
            if primary_rule.explanation:
                explanation_components.append(primary_rule.explanation)

            # Contextual explanation
            context_explanations = await self._generate_contextual_explanations(context)
            explanation_components.extend(context_explanations)

            # Historical explanation
            if self.config["enable_historical_context"]:
                historical_explanations = await self._generate_historical_explanations(
                    request.device_id, final_emotion
                )
                explanation_components.extend(historical_explanations)

            # Combine explanations
            full_explanation = " ".join(explanation_components)

            return EmotionExplanation(
                window_id=request.window_id,
                timestamp=datetime.now(),
                device_id=request.device_id,
                final_emotion=final_emotion,
                explanation_text=full_explanation,
                reasoning_steps=[
                    f"Neural model predicted: {request.neural_prediction.get('predicted_emotion', 'unknown')}",
                    f"Applied {len(rule_activations)} symbolic rules",
                    f"Primary rule: {primary_rule.rule_id}",
                    f"Context: {context.get('time_of_day', 'unknown')}, {context.get('session_duration', 'unknown')}"
                ],
                confidence_factors={
                    "neural_confidence": request.confidence_score,
                    "rule_confidence": primary_rule.confidence,
                    "context_consistency": await self._calculate_context_consistency(context)
                },
                rule_ids=[activation.rule_id for activation in rule_activations]
            )

        except Exception as e:
            logger.error(f"Error generating explanation: {e}")
            return None

    async def _generate_contextual_explanations(self, context: Dict[str, Any]) -> List[str]:
        """Generate contextual explanations"""
        explanations = []

        # Time-based explanations
        time_of_day = context.get("time_of_day", "")
        if time_of_day == "morning":
            explanations.append("Morning patterns may show increased cognitive engagement as the day begins.")
        elif time_of_day == "evening":
            explanations.append("Evening stress patterns may be influenced by daily accumulation and circadian effects.")
        elif time_of_day == "night":
            explanations.append("Night-time measurements may reflect fatigue or relaxation patterns.")

        # Session duration explanations
        session_duration = context.get("session_duration", "")
        if "short" in session_duration.lower():
            explanations.append("Short sessions may capture initial adaptation patterns.")
        elif "long" in session_duration.lower():
            explanations.append("Extended sessions may reflect fatigue or sustained attention patterns.")

        return explanations

    async def _generate_historical_explanations(
        self, device_id: str, current_emotion: str
    ) -> List[str]:
        """Generate historical explanations based on previous patterns"""
        try:
            # Get recent reasoning results from Redis
            recent_results = await self.redis_client.lrange(
                f"reasoning_stream:{device_id}", 0, 9
            )

            if not recent_results:
                return []

            # Analyze patterns
            emotions = []
            for result_str in recent_results:
                result_data = json.loads(result_str)
                emotions.append(result_data.get("final_emotion_state"))

            # Generate explanations based on patterns
            explanations = []

            if len(emotions) >= 3:
                # Check for transitions
                if len(set(emotions[-3:])) == 1:
                    explanations.append(f"Consistent {current_emotion} pattern observed over recent measurements.")
                elif emotions[-2] != current_emotion:
                    explanations.append(f"Recent transition from {emotions[-2]} to {current_emotion} may indicate situational changes.")

            return explanations

        except Exception as e:
            logger.error(f"Error generating historical explanations: {e}")
            return []

    async def _get_historical_context(self, device_id: str) -> Dict[str, Any]:
        """Get historical context for a device"""
        try:
            # Get user baseline from Redis
            baseline_key = f"user_baseline:{device_id}"
            baseline_str = await self.redis_client.get(baseline_key)

            context = {"has_baseline": False}

            if baseline_str:
                baseline_data = json.loads(baseline_str)
                context.update({
                    "has_baseline": True,
                    "baseline_emotion": baseline_data.get("dominant_emotion"),
                    "baseline_confidence": baseline_data.get("average_confidence"),
                    "established_date": baseline_data.get("established_date")
                })

            return context

        except Exception as e:
            logger.error(f"Error getting historical context: {e}")
            return {}

    async def _calculate_symbolic_adjustment(
        self, neural_prediction: Dict[str, Any], rule_activations: List[RuleActivation]
    ) -> float:
        """Calculate the adjustment made by symbolic reasoning"""
        try:
            if not rule_activations:
                return 0.0

            # Simple calculation: difference in confidence
            neural_confidence = neural_prediction.get("confidence_score", 0.0)
            max_rule_confidence = max(activation.confidence for activation in rule_activations)

            return max_rule_confidence - neural_confidence

        except Exception:
            return 0.0

    async def _calculate_context_consistency(self, context: Dict[str, Any]) -> float:
        """Calculate how consistent the context is with the emotion"""
        try:
            # Simple consistency calculation
            consistency = 0.5  # Default consistency

            # Adjust based on time of day
            time_of_day = context.get("time_of_day", "")
            if time_of_day in ["morning", "afternoon"]:
                consistency += 0.2

            # Adjust based on session duration
            session_duration = context.get("session_duration", "")
            if "medium" in session_duration.lower() or "15" in session_duration:
                consistency += 0.2

            return min(consistency, 1.0)

        except Exception:
            return 0.5

    def _get_time_of_day(self, hour: int) -> str:
        """Get time of day category from hour"""
        if 6 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 21:
            return "evening"
        else:
            return "night"

    async def _update_stats(
        self,
        latency_ms: float,
        rule_activations: List[RuleActivation],
        request: ReasoningRequest
    ):
        """Update reasoning statistics"""
        try:
            self.stats["total_reasoning_requests"] += 1
            self.stats["successful_reasonings"] += 1

            # Update average latency
            total = self.stats["successful_reasonings"]
            current_avg = self.stats["average_latency_ms"]
            self.stats["average_latency_ms"] = (
                (current_avg * (total - 1) + latency_ms) / total
            )

            # Update rules activated per request
            rules_per_request = len(rule_activations)
            current_rules_avg = self.stats["rules_activated_per_request"]
            self.stats["rules_activated_per_request"] = (
                (current_rules_avg * (total - 1) + rules_per_request) / total
            )

            self.stats["last_reasoning_time"] = datetime.now()

        except Exception as e:
            logger.error(f"Error updating statistics: {e}")

    async def get_status(self) -> Dict[str, Any]:
        """Get reasoning engine status"""
        return {
            "is_running": self.is_running,
            "statistics": self.stats,
            "configuration": self.config
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics"""
        return {
            "status": await self.get_status(),
            "performance": {
                "success_rate": (
                    self.stats["successful_reasonings"] / max(self.stats["total_reasoning_requests"], 1)
                ) * 100,
                "average_rules_per_request": self.stats["rules_activated_per_request"],
                "requests_per_minute": self.stats["total_reasoning_requests"] / max(
                    (datetime.now() - self.stats.get("start_time", datetime.now())).total_seconds() / 60, 1
                )
            }
        }