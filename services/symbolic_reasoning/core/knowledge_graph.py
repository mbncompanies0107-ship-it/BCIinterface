"""
Knowledge Graph Manager

Manages the Neo4j knowledge graph for symbolic reasoning.
Handles entities, relationships, and knowledge storage/retrieval.
"""

import asyncio
from datetime import datetime
from typing import Dict, List, Optional, Any

from neo4j import AsyncGraphDatabase
from utils.logger import get_logger

logger = get_logger(__name__)


class KnowledgeGraphManager:
    """Manages the Neo4j knowledge graph"""

    def __init__(self, driver: AsyncGraphDatabase):
        self.driver = driver
        self.is_initialized = False

    async def initialize(self):
        """Initialize the knowledge graph"""
        try:
            # Create constraints and indexes
            await self._create_constraints()

            # Load initial knowledge
            await self._load_initial_knowledge()

            self.is_initialized = True
            logger.info("Knowledge graph initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize knowledge graph: {e}")
            raise

    async def _create_constraints(self):
        """Create database constraints and indexes"""
        try:
            async with self.driver.session() as session:
                # Create uniqueness constraints
                constraints = [
                    "CREATE CONSTRAINT emotion_id_unique IF NOT EXISTS FOR (e:Emotion) REQUIRE e.id IS UNIQUE",
                    "CREATE CONSTRAINT rule_id_unique IF NOT EXISTS FOR (r:Rule) REQUIRE r.id IS UNIQUE",
                    "CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
                    "CREATE CONSTRAINT device_id_unique IF NOT EXISTS FOR (d:Device) REQUIRE d.id IS UNIQUE"
                ]

                for constraint in constraints:
                    await session.run(constraint)

                # Create indexes
                indexes = [
                    "CREATE INDEX emotion_name_index IF NOT EXISTS FOR (e:Emotion) ON (e.name)",
                    "CREATE INDEX rule_name_index IF NOT EXISTS FOR (r:Rule) ON (r.name)",
                    "CREATE INDEX user_device_index IF NOT EXISTS FOR (u:User) ON (u.device_id)",
                    "CREATE INDEX session_timestamp_index IF NOT EXISTS FOR (s:Session) ON (s.timestamp)"
                ]

                for index in indexes:
                    await session.run(index)

                logger.info("Database constraints and indexes created")

        except Exception as e:
            logger.error(f"Error creating constraints: {e}")
            raise

    async def _load_initial_knowledge(self):
        """Load initial knowledge into the graph"""
        try:
            async with self.driver.session() as session:
                # Create emotion nodes
                await self._create_emotion_nodes(session)

                # Create initial rules
                await self._create_initial_rules(session)

                # Create pattern relationships
                await self._create_pattern_relationships(session)

            logger.info("Initial knowledge loaded into graph")

        except Exception as e:
            logger.error(f"Error loading initial knowledge: {e}")
            raise

    async def _create_emotion_nodes(self, session):
        """Create emotion classification nodes"""
        emotions = [
            {
                "id": "calm_focused",
                "name": "Calm and Focused",
                "description": "Relaxed state with sustained attention",
                "valence": 0.7,
                "arousal": 0.3,
                "dominance": 0.6,
                "color": "#4CAF50"
            },
            {
                "id": "stressed_overwhelmed",
                "name": "Stressed and Overwhelmed",
                "description": "High stress with difficulty coping",
                "valence": -0.8,
                "arousal": 0.9,
                "dominance": -0.7,
                "color": "#F44336"
            },
            {
                "id": "anxious_ruminating",
                "name": "Anxious and Ruminating",
                "description": "Worried state with repetitive thoughts",
                "valence": -0.6,
                "arousal": 0.7,
                "dominance": -0.4,
                "color": "#FF9800"
            },
            {
                "id": "fatigued_disengaged",
                "name": "Fatigued and Disengaged",
                "description": "Tired state with low motivation",
                "valence": -0.3,
                "arousal": -0.5,
                "dominance": -0.6,
                "color": "#9E9E9E"
            },
            {
                "id": "relaxed_mindful",
                "name": "Relaxed and Mindful",
                "description": "Peaceful state with present-moment awareness",
                "valence": 0.8,
                "arousal": -0.2,
                "dominance": 0.5,
                "color": "#2196F3"
            }
        ]

        for emotion in emotions:
            query = """
            MERGE (e:Emotion {id: $id})
            SET e += $properties
            """
            await session.run(query, id=emotion["id"], properties=emotion)

    async def _create_initial_rules(self, session):
        """Create initial symbolic reasoning rules"""
        rules = [
            {
                "id": "beta_alpha_stress",
                "name": "High Beta/Low Alpha Stress Rule",
                "description": "Elevated beta waves with reduced alpha indicate stress",
                "conditions": {
                    "high_beta_power": True,
                    "low_alpha_power": True,
                    "high_cognitive_load": True
                },
                "conclusion": "emotion = stressed_overwhelmed",
                "confidence": 0.92,
                "explanation": "Elevated beta waves (13-30Hz) indicate active thinking, while reduced alpha suggests reduced relaxation. Combined with cognitive load metrics, this pattern typically indicates stress or overwhelm."
            },
            {
                "id": "theta_fatigue_rule",
                "name": "High Theta Fatigue Rule",
                "description": "Increased theta waves suggest fatigue or drowsiness",
                "conditions": {
                    "high_theta_power": True,
                    "low_engagement": True,
                    "reduced_alpha": True
                },
                "conclusion": "emotion = fatigued_disengaged",
                "confidence": 0.85,
                "explanation": "Increased theta waves (4-8Hz) combined with reduced engagement metrics suggest drowsiness or mental fatigue. Alpha waves indicate a resting state rather than focused attention."
            },
            {
                "id": "alpha_calm_rule",
                "name": "High Alpha Calm Rule",
                "description": "Strong alpha waves indicate calm, relaxed state",
                "conditions": {
                    "high_alpha_power": True,
                    "low_beta_power": True,
                    "stable_heart_rate": True
                },
                "conclusion": "emotion = relaxed_mindful",
                "confidence": 0.88,
                "explanation": "Prominent alpha waves (8-13Hz) are characteristic of relaxed, wakeful states. Low beta activity suggests reduced cognitive processing, indicating a calm, mindful state."
            },
            {
                "id": "balanced_focus_rule",
                "name": "Balanced Focus Rule",
                "description": "Balanced frequency patterns indicate focused attention",
                "conditions": {
                    "moderate_beta_power": True,
                    "stable_alpha_power": True,
                    "low_artifact_level": True
                },
                "conclusion": "emotion = calm_focused",
                "confidence": 0.79,
                "explanation": "A balanced pattern with moderate beta activity for cognitive processing combined with stable alpha rhythms suggests a state of calm focus and sustained attention."
            }
        ]

        for rule in rules:
            query = """
            MERGE (r:Rule {id: $id})
            SET r += $properties
            """
            await session.run(query, id=rule["id"], properties=rule)

    async def _create_pattern_relationships(self, session):
        """Create relationships between patterns and emotions"""
        relationships = [
            {
                "pattern": "high_beta_pattern",
                "emotion": "stressed_overwhelmed",
                "relationship": "INDICATES",
                "strength": 0.9
            },
            {
                "pattern": "high_theta_pattern",
                "emotion": "fatigued_disengaged",
                "relationship": "INDICATES",
                "strength": 0.8
            },
            {
                "pattern": "high_alpha_pattern",
                "emotion": "relaxed_mindful",
                "relationship": "INDICATES",
                "strength": 0.85
            },
            {
                "pattern": "balanced_pattern",
                "emotion": "calm_focused",
                "relationship": "INDICATES",
                "strength": 0.75
            }
        ]

        for rel in relationships:
            query = """
            MATCH (p:Pattern {id: $pattern}), (e:Emotion {id: $emotion})
            MERGE (p)-[r:INDICATES]->(e)
            SET r.strength = $strength
            """
            await session.run(query, **rel)

    async def get_entities(self, entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get entities from the knowledge graph"""
        try:
            async with self.driver.session() as session:
                if entity_type:
                    query = f"MATCH (e:{entity_type}) RETURN e"
                else:
                    query = "MATCH (e) RETURN labels(e) as type, e"

                result = await session.run(query)
                entities = []
                async for record in result:
                    entity_data = dict(record["e"])
                    if entity_type:
                        entity_data["type"] = entity_type
                    else:
                        entity_data["type"] = record["type"][0] if record["type"] else "Unknown"
                    entities.append(entity_data)

                return entities

        except Exception as e:
            logger.error(f"Error getting entities: {e}")
            return []

    async def get_relationships(self, entity_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get relationships from the knowledge graph"""
        try:
            async with self.driver.session() as session:
                if entity_id:
                    query = """
                    MATCH (e)-[r]->(t)
                    WHERE e.id = $entity_id OR t.id = $entity_id
                    RETURN e, r, t
                    """
                    result = await session.run(query, entity_id=entity_id)
                else:
                    query = """
                    MATCH (e)-[r]->(t)
                    RETURN e, r, t
                    LIMIT 100
                    """
                    result = await session.run(query)

                relationships = []
                async for record in result:
                    rel_data = {
                        "source": dict(record["e"]),
                        "relationship": dict(record["r"]),
                        "target": dict(record["t"])
                    }
                    relationships.append(rel_data)

                return relationships

        except Exception as e:
            logger.error(f"Error getting relationships: {e}")
            return []

    async def add_entity(self, entity_type: str, properties: Dict[str, Any]) -> bool:
        """Add a new entity to the knowledge graph"""
        try:
            async with self.driver.session() as session:
                query = f"""
                CREATE (e:{entity_type})
                SET e += $properties
                RETURN e
                """
                result = await session.run(query, properties=properties)
                record = await result.single()

                if record:
                    logger.info(f"Created {entity_type} entity: {properties.get('id', 'unknown')}")
                    return True
                return False

        except Exception as e:
            logger.error(f"Error adding entity: {e}")
            return False

    async def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str,
        properties: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Add a relationship between entities"""
        try:
            async with self.driver.session() as session:
                query = """
                MATCH (s), (t)
                WHERE s.id = $source_id AND t.id = $target_id
                CREATE (s)-[r:""" + relationship_type + """]->(t)
                SET r += $properties
                RETURN r
                """
                result = await session.run(
                    query,
                    source_id=source_id,
                    target_id=target_id,
                    properties=properties or {}
                )
                record = await result.single()

                if record:
                    logger.info(f"Created relationship: {source_id} -[{relationship_type}]-> {target_id}")
                    return True
                return False

        except Exception as e:
            logger.error(f"Error adding relationship: {e}")
            return False

    async def query_knowledge(
        self,
        query: str,
        parameters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Execute a custom Cypher query"""
        try:
            async with self.driver.session() as session:
                result = await session.run(query, parameters or {})
                records = []
                async for record in result:
                    records.append(dict(record))
                return records

        except Exception as e:
            logger.error(f"Error executing query: {e}")
            return []

    async def update_entity(self, entity_id: str, properties: Dict[str, Any]) -> bool:
        """Update an entity's properties"""
        try:
            async with self.driver.session() as session:
                query = """
                MATCH (e) WHERE e.id = $entity_id
                SET e += $properties
                RETURN e
                """
                result = await session.run(query, entity_id=entity_id, properties=properties)
                record = await result.single()

                if record:
                    logger.info(f"Updated entity: {entity_id}")
                    return True
                return False

        except Exception as e:
            logger.error(f"Error updating entity: {e}")
            return False

    async def delete_entity(self, entity_id: str) -> bool:
        """Delete an entity and its relationships"""
        try:
            async with self.driver.session() as session:
                query = """
                MATCH (e) WHERE e.id = $entity_id
                DETACH DELETE e
                """
                await session.run(query, entity_id=entity_id)
                logger.info(f"Deleted entity: {entity_id}")
                return True

        except Exception as e:
            logger.error(f"Error deleting entity: {e}")
            return False

    async def get_metrics(self) -> Dict[str, Any]:
        """Get knowledge graph metrics"""
        try:
            async with self.driver.session() as session:
                # Count entities by type
                entity_counts = {}
                entity_types = ["Emotion", "Rule", "User", "Device", "Session", "Pattern"]

                for entity_type in entity_types:
                    result = await session.run(f"MATCH (e:{entity_type}) RETURN count(e) as count")
                    record = await result.single()
                    entity_counts[entity_type.lower()] = record["count"] if record else 0

                # Count relationships
                result = await session.run("MATCH ()-[r]->() RETURN count(r) as count")
                record = await result.single()
                relationship_count = record["count"] if record else 0

                return {
                    "entity_counts": entity_counts,
                    "relationship_count": relationship_count,
                    "total_entities": sum(entity_counts.values()),
                    "is_initialized": self.is_initialized
                }

        except Exception as e:
            logger.error(f"Error getting metrics: {e}")
            return {}