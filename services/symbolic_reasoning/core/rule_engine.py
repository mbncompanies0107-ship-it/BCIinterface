"""
Rule Engine

Manages symbolic reasoning rules and their evaluation.
Handles rule creation, storage, evaluation, and optimization.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any, Union

from core.knowledge_graph import KnowledgeGraphManager
from models.rules import Rule, RuleActivation, RuleCondition
from utils.logger import get_logger

logger = get_logger(__name__)


class RuleEngine:
    """Manages symbolic reasoning rules"""

    def __init__(self, knowledge_graph: KnowledgeGraphManager):
        self.knowledge_graph = knowledge_graph
        self.is_initialized = False
        self.rules_cache = {}
        self.cache_ttl = 300  # 5 minutes

    async def initialize(self):
        """Initialize the rule engine"""
        try:
            # Load rules from knowledge graph
            await self._load_rules()

            self.is_initialized = True
            logger.info("Rule engine initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize rule engine: {e}")
            raise

    async def _load_rules(self):
        """Load rules from the knowledge graph"""
        try:
            rules_data = await self.knowledge_graph.get_entities("Rule")
            self.rules_cache = {}

            for rule_data in rules_data:
                rule = Rule(
                    rule_id=rule_data.get("id"),
                    name=rule_data.get("name"),
                    description=rule_data.get("description"),
                    conditions=rule_data.get("conditions", {}),
                    conclusion=rule_data.get("conclusion"),
                    confidence=rule_data.get("confidence", 0.0),
                    explanation=rule_data.get("explanation"),
                    priority=rule_data.get("priority", 1),
                    created_at=datetime.fromisoformat(rule_data.get("created_at", datetime.now().isoformat())),
                    updated_at=datetime.fromisoformat(rule_data.get("updated_at", datetime.now().isoformat())),
                    is_active=rule_data.get("is_active", True)
                )
                self.rules_cache[rule.rule_id] = rule

            logger.info(f"Loaded {len(self.rules_cache)} rules from knowledge graph")

        except Exception as e:
            logger.error(f"Error loading rules: {e}")

    async def get_applicable_rules(
        self,
        neural_features: Dict[str, Any],
        context: Dict[str, Any]
    ) -> List[Rule]:
        """Get rules that are potentially applicable to the current situation"""
        try:
            applicable_rules = []

            # Combine features and context for evaluation
            evaluation_context = {**neural_features, **context}

            for rule in self.rules_cache.values():
                if not rule.is_active:
                    continue

                # Quick check if rule conditions might be met
                if await self._quick_rule_check(rule, evaluation_context):
                    applicable_rules.append(rule)

            # Sort by priority and confidence
            applicable_rules.sort(key=lambda r: (r.priority, r.confidence), reverse=True)

            return applicable_rules

        except Exception as e:
            logger.error(f"Error getting applicable rules: {e}")
            return []

    async def evaluate_rule(
        self,
        rule: Rule,
        neural_features: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Optional[RuleActivation]:
        """Evaluate a specific rule"""
        try:
            # Combine features and context
            evaluation_context = {**neural_features, **context}

            # Evaluate all conditions
            condition_results = []
            for condition_name, condition_value in rule.conditions.items():
                result = await self._evaluate_condition(
                    condition_name, condition_value, evaluation_context
                )
                condition_results.append(result)

            # Determine if rule is activated (all conditions must be true)
            rule_activated = all(condition_results)

            if rule_activated:
                # Calculate confidence based on how well conditions match
                confidence = await self._calculate_rule_confidence(
                    rule, evaluation_context, condition_results
                )

                return RuleActivation(
                    rule_id=rule.rule_id,
                    rule_name=rule.name,
                    confidence=confidence,
                    conditions_met=condition_results,
                    conclusion=rule.conclusion,
                    explanation=rule.explanation,
                    evaluation_timestamp=datetime.now(),
                    evidence=await self._gather_evidence(rule, evaluation_context)
                )

            return None

        except Exception as e:
            logger.error(f"Error evaluating rule {rule.rule_id}: {e}")
            return None

    async def _quick_rule_check(self, rule: Rule, context: Dict[str, Any]) -> bool:
        """Quick check if rule might be applicable"""
        try:
            # Check if any required condition keys are present
            for condition_key in rule.conditions.keys():
                # Extract the main feature name from condition key
                feature_name = condition_key.split("_")[0]
                if feature_name in context:
                    return True
            return False

        except Exception:
            return False

    async def _evaluate_condition(
        self,
        condition_name: str,
        condition_value: Any,
        context: Dict[str, Any]
    ) -> bool:
        """Evaluate a single condition"""
        try:
            # Handle different types of conditions
            if isinstance(condition_value, bool):
                # Boolean condition - check if feature exists and is True
                return bool(context.get(condition_name, False) == condition_value)

            elif isinstance(condition_value, (int, float)):
                # Numeric condition - compare thresholds
                context_value = context.get(condition_name, 0)
                return await self._evaluate_numeric_condition(
                    condition_name, condition_value, context_value
                )

            elif isinstance(condition_value, str):
                # String condition - exact match or contains
                context_value = str(context.get(condition_name, ""))
                return condition_value.lower() in context_value.lower()

            elif isinstance(condition_value, dict):
                # Complex condition with operators
                return await self._evaluate_complex_condition(
                    condition_name, condition_value, context
                )

            elif isinstance(condition_value, list):
                # List condition - check if context value is in list
                context_value = context.get(condition_name)
                return context_value in condition_value

            else:
                # Default comparison
                return context.get(condition_name) == condition_value

        except Exception as e:
            logger.warning(f"Error evaluating condition {condition_name}: {e}")
            return False

    async def _evaluate_numeric_condition(
        self,
        condition_name: str,
        threshold: float,
        context_value: float
    ) -> bool:
        """Evaluate numeric conditions with appropriate thresholds"""
        try:
            # Determine condition type from name
            if "high" in condition_name.lower():
                return context_value > threshold
            elif "low" in condition_name.lower():
                return context_value < threshold
            elif "moderate" in condition_name.lower():
                # Check if value is within reasonable range around threshold
                return abs(context_value - threshold) < (threshold * 0.3)
            else:
                # Default: greater than threshold
                return context_value > threshold

        except Exception:
            return False

    async def _evaluate_complex_condition(
        self,
        condition_name: str,
        condition_spec: Dict[str, Any],
        context: Dict[str, Any]
    ) -> bool:
        """Evaluate complex conditions with operators"""
        try:
            operator = condition_spec.get("operator", "equals")
            value = condition_spec.get("value")
            context_value = context.get(condition_name)

            if operator == "equals":
                return context_value == value
            elif operator == "greater_than":
                return context_value > value
            elif operator == "less_than":
                return context_value < value
            elif operator == "between":
                min_val, max_val = value
                return min_val <= context_value <= max_val
            elif operator == "contains":
                return str(value) in str(context_value)
            else:
                return False

        except Exception:
            return False

    async def _calculate_rule_confidence(
        self,
        rule: Rule,
        context: Dict[str, Any],
        condition_results: List[bool]
    ) -> float:
        """Calculate confidence for rule activation"""
        try:
            # Base confidence from rule
            base_confidence = rule.confidence

            # Adjust based on how well conditions match
            # For simplicity, use condition satisfaction rate
            condition_satisfaction = sum(condition_results) / len(condition_results)

            # Weight the base confidence and condition satisfaction
            final_confidence = base_confidence * 0.7 + condition_satisfaction * 0.3

            # Apply contextual factors
            contextual_adjustment = await self._get_contextual_confidence_adjustment(rule, context)
            final_confidence *= contextual_adjustment

            return min(max(final_confidence, 0.0), 1.0)

        except Exception:
            return rule.confidence

    async def _get_contextual_confidence_adjustment(
        self,
        rule: Rule,
        context: Dict[str, Any]
    ) -> float:
        """Get contextual adjustment for rule confidence"""
        try:
            adjustment = 1.0

            # Time-based adjustments
            time_of_day = context.get("time_of_day", "")
            if "evening" in time_of_day.lower() and "stress" in rule.rule_id:
                adjustment *= 1.1  # Stress rules more reliable in evening
            elif "morning" in time_of_day.lower() and "focus" in rule.rule_id:
                adjustment *= 1.05  # Focus rules more reliable in morning

            # Session duration adjustments
            session_duration = context.get("session_duration", "")
            if "long" in session_duration.lower() and "fatigue" in rule.rule_id:
                adjustment *= 1.15  # Fatigue rules more reliable in long sessions

            return adjustment

        except Exception:
            return 1.0

    async def _gather_evidence(
        self,
        rule: Rule,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Gather evidence supporting the rule activation"""
        try:
            evidence = {}

            # Collect relevant features
            for condition_key in rule.conditions.keys():
                if condition_key in context:
                    evidence[condition_key] = {
                        "value": context[condition_key],
                        "condition": rule.conditions[condition_key],
                        "satisfied": await self._evaluate_condition(
                            condition_key, rule.conditions[condition_key], context
                        )
                    }

            # Add contextual evidence
            evidence["context"] = {
                "time_of_day": context.get("time_of_day"),
                "session_duration": context.get("session_duration"),
                "device_id": context.get("device_id")
            }

            return evidence

        except Exception as e:
            logger.error(f"Error gathering evidence: {e}")
            return {}

    async def create_rule(self, rule_data: Dict[str, Any]) -> Rule:
        """Create a new rule"""
        try:
            rule = Rule(
                rule_id=rule_data.get("rule_id", str(uuid.uuid4())),
                name=rule_data.get("name"),
                description=rule_data.get("description"),
                conditions=rule_data.get("conditions", {}),
                conclusion=rule_data.get("conclusion"),
                confidence=rule_data.get("confidence", 0.5),
                explanation=rule_data.get("explanation"),
                priority=rule_data.get("priority", 1),
                created_at=datetime.now(),
                updated_at=datetime.now(),
                is_active=rule_data.get("is_active", True)
            )

            # Store in knowledge graph
            rule_properties = {
                "id": rule.rule_id,
                "name": rule.name,
                "description": rule.description,
                "conditions": rule.conditions,
                "conclusion": rule.conclusion,
                "confidence": rule.confidence,
                "explanation": rule.explanation,
                "priority": rule.priority,
                "created_at": rule.created_at.isoformat(),
                "updated_at": rule.updated_at.isoformat(),
                "is_active": rule.is_active
            }

            success = await self.knowledge_graph.add_entity("Rule", rule_properties)
            if success:
                # Update cache
                self.rules_cache[rule.rule_id] = rule
                logger.info(f"Created new rule: {rule.rule_id}")
                return rule
            else:
                raise Exception("Failed to store rule in knowledge graph")

        except Exception as e:
            logger.error(f"Error creating rule: {e}")
            raise

    async def update_rule(self, rule_id: str, rule_data: Dict[str, Any]) -> Optional[Rule]:
        """Update an existing rule"""
        try:
            if rule_id not in self.rules_cache:
                return None

            existing_rule = self.rules_cache[rule_id]

            # Update fields
            if "name" in rule_data:
                existing_rule.name = rule_data["name"]
            if "description" in rule_data:
                existing_rule.description = rule_data["description"]
            if "conditions" in rule_data:
                existing_rule.conditions = rule_data["conditions"]
            if "conclusion" in rule_data:
                existing_rule.conclusion = rule_data["conclusion"]
            if "confidence" in rule_data:
                existing_rule.confidence = rule_data["confidence"]
            if "explanation" in rule_data:
                existing_rule.explanation = rule_data["explanation"]
            if "priority" in rule_data:
                existing_rule.priority = rule_data["priority"]
            if "is_active" in rule_data:
                existing_rule.is_active = rule_data["is_active"]

            existing_rule.updated_at = datetime.now()

            # Update in knowledge graph
            rule_properties = {
                "name": existing_rule.name,
                "description": existing_rule.description,
                "conditions": existing_rule.conditions,
                "conclusion": existing_rule.conclusion,
                "confidence": existing_rule.confidence,
                "explanation": existing_rule.explanation,
                "priority": existing_rule.priority,
                "updated_at": existing_rule.updated_at.isoformat(),
                "is_active": existing_rule.is_active
            }

            success = await self.knowledge_graph.update_entity(rule_id, rule_properties)
            if success:
                # Update cache
                self.rules_cache[rule_id] = existing_rule
                logger.info(f"Updated rule: {rule_id}")
                return existing_rule
            else:
                raise Exception("Failed to update rule in knowledge graph")

        except Exception as e:
            logger.error(f"Error updating rule {rule_id}: {e}")
            return None

    async def delete_rule(self, rule_id: str) -> bool:
        """Delete a rule"""
        try:
            if rule_id not in self.rules_cache:
                return False

            # Delete from knowledge graph
            success = await self.knowledge_graph.delete_entity(rule_id)
            if success:
                # Remove from cache
                del self.rules_cache[rule_id]
                logger.info(f"Deleted rule: {rule_id}")
                return True
            else:
                return False

        except Exception as e:
            logger.error(f"Error deleting rule {rule_id}: {e}")
            return False

    async def get_all_rules(self) -> List[Rule]:
        """Get all rules"""
        return list(self.rules_cache.values())

    async def get_rule(self, rule_id: str) -> Optional[Rule]:
        """Get a specific rule by ID"""
        return self.rules_cache.get(rule_id)

    async def get_metrics(self) -> Dict[str, Any]:
        """Get rule engine metrics"""
        try:
            total_rules = len(self.rules_cache)
            active_rules = sum(1 for rule in self.rules_cache.values() if rule.is_active)

            # Count rules by conclusion
            conclusion_counts = {}
            for rule in self.rules_cache.values():
                conclusion = rule.conclusion
                conclusion_counts[conclusion] = conclusion_counts.get(conclusion, 0) + 1

            return {
                "total_rules": total_rules,
                "active_rules": active_rules,
                "inactive_rules": total_rules - active_rules,
                "conclusion_distribution": conclusion_counts,
                "is_initialized": self.is_initialized
            }

        except Exception as e:
            logger.error(f"Error getting metrics: {e}")
            return {}