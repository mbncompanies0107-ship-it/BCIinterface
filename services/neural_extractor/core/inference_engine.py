"""
Inference Engine

Handles real-time inference processing and result management.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import deque

import redis.asyncio as redis
from kafka import KafkaProducer
from kafka.errors import KafkaError

from core.neural_model import CNNLSTMEmotionClassifier
from models.inference import InferenceRequest, InferenceResult
from utils.logger import get_logger

logger = get_logger(__name__)


class InferenceEngine:
    """Handles real-time inference processing"""

    def __init__(self, neural_model: CNNLSTMEmotionClassifier, redis_client: redis.Redis):
        self.neural_model = neural_model
        self.redis_client = redis_client
        self.is_running = False
        self.processing_task = None

        # Inference queue for batch processing
        self.inference_queue = deque(maxlen=1000)
        self.batch_size = 10
        self.batch_timeout = 0.1  # seconds

        # Statistics
        self.stats = {
            "total_inferences": 0,
            "successful_inferences": 0,
            "failed_inferences": 0,
            "average_latency_ms": 0.0,
            "queue_size": 0,
            "last_inference_time": None
        }

        # Configuration
        self.config = {
            "max_concurrent_inferences": 50,
            "batch_processing": True,
            "cache_results": True,
            "cache_ttl": 3600  # 1 hour
        }

    async def start(self):
        """Start the inference engine"""
        try:
            self.is_running = True
            self.processing_task = asyncio.create_task(self._processing_loop())
            logger.info("Inference engine started")
        except Exception as e:
            logger.error(f"Failed to start inference engine: {e}")
            raise

    async def stop(self):
        """Stop the inference engine"""
        try:
            self.is_running = False
            if self.processing_task:
                self.processing_task.cancel()
                try:
                    await self.processing_task
                except asyncio.CancelledError:
                    pass
            logger.info("Inference engine stopped")
        except Exception as e:
            logger.error(f"Error stopping inference engine: {e}")

    async def process_inference(self, request: InferenceRequest) -> InferenceResult:
        """Process a single inference request"""
        try:
            start_time = time.time()

            # Check cache first if enabled
            if self.config["cache_results"]:
                cached_result = await self._get_cached_result(request)
                if cached_result:
                    logger.debug(f"Using cached result for request {request.request_id}")
                    return cached_result

            # Perform inference
            emotion_prediction, neural_embedding = self.neural_model.predict(request.features)

            # Create result
            processing_latency_ms = (time.time() - start_time) * 1000

            result = InferenceResult(
                request_id=request.request_id,
                window_id=request.window_id,
                device_id=request.device_id,
                timestamp=datetime.now(),
                emotion_prediction=emotion_prediction,
                neural_embedding=neural_embedding,
                processing_latency_ms=processing_latency_ms,
                model_version=self.neural_model.model_version,
                confidence_score=emotion_prediction.confidence_score,
                metadata={
                    "request_type": request.request_type,
                    "inference_engine": "CNN-LSTM",
                    "cache_hit": False
                }
            )

            # Update statistics
            await self._update_stats(processing_latency_ms, True)

            # Cache result if enabled
            if self.config["cache_results"]:
                await self._cache_result(request, result)

            # Send to symbolic reasoning engine via Kafka
            await self._send_to_symbolic_reasoning(result)

            return result

        except Exception as e:
            logger.error(f"Error processing inference request {request.request_id}: {e}")
            await self._update_stats(0, False)  # latency not available for failed inference

            # Return error result
            return InferenceResult(
                request_id=request.request_id,
                window_id=request.window_id,
                device_id=request.device_id,
                timestamp=datetime.now(),
                emotion_prediction=None,
                neural_embedding=None,
                processing_latency_ms=0.0,
                model_version=self.neural_model.model_version,
                confidence_score=0.0,
                metadata={
                    "error": str(e),
                    "request_type": request.request_type,
                    "inference_engine": "CNN-LSTM"
                }
            )

    async def _processing_loop(self):
        """Main processing loop for batch processing"""
        logger.info("Starting inference processing loop")

        while self.is_running:
            try:
                if self.config["batch_processing"]:
                    await self._process_batch()
                else:
                    # Process single inferences as they arrive
                    await asyncio.sleep(0.01)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")
                await asyncio.sleep(0.1)

    async def _process_batch(self):
        """Process a batch of inference requests"""
        try:
            if not self.inference_queue:
                await asyncio.sleep(self.batch_timeout / 10)
                return

            # Collect batch
            batch = []
            batch_start_time = time.time()

            while (len(batch) < self.batch_size and
                   time.time() - batch_start_time < self.batch_timeout):
                if self.inference_queue:
                    batch.append(self.inference_queue.popleft())
                else:
                    await asyncio.sleep(0.001)

            if not batch:
                return

            # Process batch in parallel
            tasks = [self.process_inference(request) for request in batch]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Handle results
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Error in batch inference {i}: {result}")
                else:
                    # Results are automatically stored and sent in process_inference
                    pass

            logger.debug(f"Processed batch of {len(batch)} inferences")

        except Exception as e:
            logger.error(f"Error processing batch: {e}")

    async def _get_cached_result(self, request: InferenceRequest) -> Optional[InferenceResult]:
        """Get cached result for a request"""
        try:
            # Create cache key from features
            cache_key = await self._create_cache_key(request)

            result_str = await self.redis_client.get(f"inference_cache:{cache_key}")

            if result_str:
                result_data = json.loads(result_str)
                return InferenceResult(**result_data)

            return None

        except Exception as e:
            logger.warning(f"Error getting cached result: {e}")
            return None

    async def _cache_result(self, request: InferenceRequest, result: InferenceResult):
        """Cache an inference result"""
        try:
            cache_key = await self._create_cache_key(request)

            result_data = result.dict()

            await self.redis_client.setex(
                f"inference_cache:{cache_key}",
                self.config["cache_ttl"],
                json.dumps(result_data, default=str)
            )

        except Exception as e:
            logger.warning(f"Error caching result: {e}")

    async def _create_cache_key(self, request: InferenceRequest) -> str:
        """Create cache key from request features"""
        try:
            # Simple hash of features (in production, use more sophisticated method)
            import hashlib
            features_str = json.dumps(request.features, sort_keys=True)
            hash_obj = hashlib.md5(features_str.encode())
            return hash_obj.hexdigest()
        except Exception:
            # Fallback to request ID
            return request.request_id

    async def _send_to_symbolic_reasoning(self, result: InferenceResult):
        """Send inference result to symbolic reasoning engine"""
        try:
            # Prepare message for symbolic reasoning
            message = {
                "inference_id": result.request_id,
                "window_id": result.window_id,
                "device_id": result.device_id,
                "timestamp": result.timestamp.isoformat(),
                "emotion_prediction": result.emotion_prediction.dict() if result.emotion_prediction else None,
                "neural_embedding": result.neural_embedding.dict() if result.neural_embedding else None,
                "confidence_score": result.confidence_score,
                "model_version": result.model_version,
                "metadata": result.metadata
            }

            # In a full implementation, this would use KafkaProducer
            # For now, just log and store in Redis for symbolic reasoning to pick up
            await self.redis_client.lpush(
                f"neural_results:{result.device_id}",
                json.dumps(message, default=str)
            )

            # Keep only last 100 results per device
            await self.redis_client.ltrim(f"neural_results:{result.device_id}", 0, 99)

            logger.debug(f"Sent inference result {result.request_id} to symbolic reasoning")

        except Exception as e:
            logger.error(f"Error sending result to symbolic reasoning: {e}")

    async def _update_stats(self, latency_ms: float, success: bool):
        """Update inference statistics"""
        try:
            self.stats["total_inferences"] += 1

            if success:
                self.stats["successful_inferences"] += 1

                # Update average latency
                total_successful = self.stats["successful_inferences"]
                current_avg = self.stats["average_latency_ms"]
                self.stats["average_latency_ms"] = (
                    (current_avg * (total_successful - 1) + latency_ms) / total_successful
                )
            else:
                self.stats["failed_inferences"] += 1

            self.stats["queue_size"] = len(self.inference_queue)
            self.stats["last_inference_time"] = datetime.now()

        except Exception as e:
            logger.error(f"Error updating statistics: {e}")

    async def get_status(self) -> Dict[str, Any]:
        """Get inference engine status"""
        return {
            "is_running": self.is_running,
            "queue_size": len(self.inference_queue),
            "statistics": self.stats,
            "configuration": self.config
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics"""
        return {
            "status": await self.get_status(),
            "model_metrics": await self.neural_model.get_metrics(),
            "performance": {
                "success_rate": (
                    self.stats["successful_inferences"] / max(self.stats["total_inferences"], 1)
                ) * 100,
                "failure_rate": (
                    self.stats["failed_inferences"] / max(self.stats["total_inferences"], 1)
                ) * 100,
                "throughput_per_second": self.stats["total_inferences"] / max(
                    (datetime.now() - self.stats.get("start_time", datetime.now())).total_seconds(), 1
                )
            }
        }