"""
Neural Feature Extractor Service

Implements CNN-LSTM architecture for emotion classification and feature extraction.
Serves models via TorchServe and provides inference endpoints.
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

import numpy as np
import redis.asyncio as redis
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from kafka import KafkaConsumer, KafkaError
import structlog

from core.neural_model import CNNLSTMEmotionClassifier
from core.model_server import ModelServer
from core.inference_engine import InferenceEngine
from models.prediction import EmotionPrediction, NeuralEmbedding
from models.inference import InferenceRequest, InferenceResult
from utils.logger import get_logger

logger = get_logger(__name__)

# Global variables
neural_model: CNNLSTMEmotionClassifier
model_server: ModelServer
inference_engine: InferenceEngine
redis_client: redis.Redis
kafka_consumer: KafkaConsumer


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global neural_model, model_server, inference_engine, redis_client, kafka_consumer

    logger.info("Starting Neural Feature Extractor Service")

    # Initialize Redis connection
    try:
        redis_client = redis.from_url("redis://redis:6379", decode_responses=True)
        await redis_client.ping()
        logger.info("Connected to Redis")
    except Exception as e:
        logger.error(f"Failed to connect to Redis: {e}")
        raise

    # Initialize neural model
    try:
        neural_model = CNNLSTMEmotionClassifier()
        await neural_model.initialize()
        logger.info("Neural model initialized")
    except Exception as e:
        logger.error(f"Failed to initialize neural model: {e}")
        raise

    # Initialize model server
    try:
        model_server = ModelServer(neural_model)
        await model_server.start()
        logger.info("Model server started")
    except Exception as e:
        logger.error(f"Failed to start model server: {e}")
        raise

    # Initialize inference engine
    try:
        inference_engine = InferenceEngine(neural_model, redis_client)
        await inference_engine.start()
        logger.info("Inference engine started")
    except Exception as e:
        logger.error(f"Failed to start inference engine: {e}")
        raise

    # Initialize Kafka consumer
    try:
        kafka_consumer = KafkaConsumer(
            'eeg_processed_data',
            bootstrap_servers=['kafka:9092'],
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            key_deserializer=lambda k: k.decode('utf-8') if k else None,
            group_id='neural_extractor_service',
            auto_offset_reset='latest',
            enable_auto_commit=True
        )

        # Start Kafka consumption in background
        asyncio.create_task(consume_processed_data())
        logger.info("Kafka consumer initialized")

    except Exception as e:
        logger.error(f"Failed to initialize Kafka consumer: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down Neural Feature Extractor Service")
    await inference_engine.stop()
    await model_server.stop()
    kafka_consumer.close()
    await redis_client.close()


# Initialize FastAPI app
app = FastAPI(
    title="Neural Feature Extractor Service",
    description="CNN-LSTM model for emotion classification and feature extraction",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def consume_processed_data():
    """Consume processed EEG data from Kafka"""
    logger.info("Starting consumption of processed EEG data")

    while True:
        try:
            # Poll for messages
            message_batch = kafka_consumer.poll(timeout_ms=1000)

            for topic_partition, messages in message_batch.items():
                for message in messages:
                    try:
                        await process_eeg_features(message.value)
                    except Exception as e:
                        logger.error(f"Error processing EEG features: {e}")

            # Commit offsets
            kafka_consumer.commit_async()

        except Exception as e:
            logger.error(f"Error in Kafka consumer: {e}")
            await asyncio.sleep(5)  # Wait before retrying


async def process_eeg_features(data: Dict[str, Any]):
    """Process EEG features and generate predictions"""
    try:
        # Extract features from processed data
        if "features" not in data:
            logger.warning("No features found in processed data")
            return

        features = data["features"]
        window_id = data.get("window_id", str(uuid.uuid4()))
        device_id = data.get("device_id", "unknown")

        # Create inference request
        inference_request = InferenceRequest(
            request_id=str(uuid.uuid4()),
            window_id=window_id,
            device_id=device_id,
            features=features,
            timestamp=datetime.now(),
            request_type="emotion_classification"
        )

        # Process inference
        result = await inference_engine.process_inference(inference_request)

        # Store result in Redis
        await store_inference_result(result)

        logger.debug(f"Processed inference for window {window_id} from device {device_id}")

    except Exception as e:
        logger.error(f"Error processing EEG features: {e}")


async def store_inference_result(result: InferenceResult):
    """Store inference result in Redis"""
    try:
        result_data = {
            "request_id": result.request_id,
            "window_id": result.window_id,
            "device_id": result.device_id,
            "timestamp": result.timestamp.isoformat(),
            "emotion_prediction": result.emotion_prediction.dict() if result.emotion_prediction else None,
            "neural_embedding": result.neural_embedding.dict() if result.neural_embedding else None,
            "processing_latency_ms": result.processing_latency_ms,
            "model_version": result.model_version,
            "confidence_score": result.confidence_score,
            "metadata": result.metadata
        }

        # Store in Redis with TTL (24 hours)
        await redis_client.setex(
            f"inference:{result.request_id}",
            86400,
            json.dumps(result_data, default=str)
        )

        # Also add to device-specific inference stream
        await redis_client.lpush(
            f"inference_stream:{result.device_id}",
            json.dumps(result_data, default=str)
        )

        # Keep only last 1000 inferences per device
        await redis_client.ltrim(f"inference_stream:{result.device_id}", 0, 999)

    except Exception as e:
        logger.error(f"Error storing inference result: {e}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check Redis connection
        await redis_client.ping()

        # Check model server status
        model_server_status = await model_server.get_status()

        # Check inference engine status
        inference_status = await inference_engine.get_status()

        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "redis": "connected",
                "model_server": model_server_status,
                "inference_engine": inference_status
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {e}")


@app.post("/predict", response_model=InferenceResult)
async def predict_emotion(inference_request: InferenceRequest):
    """
    Predict emotion from EEG features

    Expected inference_request format:
    {
        "window_id": "window_identifier",
        "device_id": "device_identifier",
        "features": {
            "band_power": {...},
            "hjorth_parameters": {...},
            "statistical_features": {...},
            "connectivity_matrix": [...]
        },
        "request_type": "emotion_classification"
    }
    """
    try:
        # Process inference
        result = await inference_engine.process_inference(inference_request)

        # Store result
        await store_inference_result(result)

        logger.info(f"Generated prediction for window {inference_request.window_id}")
        return result

    except Exception as e:
        logger.error(f"Failed to generate prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate prediction: {e}")


@app.get("/inference/{request_id}")
async def get_inference_result(request_id: str):
    """Get inference result by request ID"""
    try:
        result_str = await redis_client.get(f"inference:{request_id}")

        if not result_str:
            raise HTTPException(status_code=404, detail="Inference result not found")

        result_data = json.loads(result_str)
        return result_data

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get inference result: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get inference result: {e}")


@app.get("/devices/{device_id}/latest")
async def get_latest_inferences(device_id: str, limit: int = 10):
    """Get latest inference results for a device"""
    try:
        # Get latest inferences from Redis
        inferences = await redis_client.lrange(f"inference_stream:{device_id}", 0, limit - 1)

        results = []
        for inference_str in inferences:
            inference_data = json.loads(inference_str)
            results.append(inference_data)

        return {
            "device_id": device_id,
            "count": len(results),
            "inferences": results
        }

    except Exception as e:
        logger.error(f"Failed to get latest inferences: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get latest inferences: {e}")


@app.get("/model/info")
async def get_model_info():
    """Get model information"""
    try:
        model_info = await neural_model.get_model_info()
        return model_info
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {e}")


@app.post("/model/load")
async def load_model(model_path: str):
    """Load a specific model"""
    try:
        success = await neural_model.load_model(model_path)

        if success:
            logger.info(f"Model loaded successfully: {model_path}")
            return {"message": f"Model loaded successfully: {model_path}"}
        else:
            raise HTTPException(status_code=400, detail="Failed to load model")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


@app.get("/predictions/{window_id}/emotion")
async def get_emotion_prediction(window_id: str):
    """Get emotion prediction for a specific window"""
    try:
        # Find inference result by window_id
        # This would require a more sophisticated index in production
        pattern = f"inference:*"
        keys = await redis_client.keys(pattern)

        for key in keys:
            result_str = await redis_client.get(key)
            if result_str:
                result_data = json.loads(result_str)
                if result_data.get("window_id") == window_id:
                    return result_data.get("emotion_prediction")

        raise HTTPException(status_code=404, detail="Emotion prediction not found for this window")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get emotion prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get emotion prediction: {e}")


@app.get("/embeddings/{window_id}")
async def get_neural_embedding(window_id: str):
    """Get neural embedding for a specific window"""
    try:
        # Find inference result by window_id
        pattern = f"inference:*"
        keys = await redis_client.keys(pattern)

        for key in keys:
            result_str = await redis_client.get(key)
            if result_str:
                result_data = json.loads(result_str)
                if result_data.get("window_id") == window_id:
                    return result_data.get("neural_embedding")

        raise HTTPException(status_code=404, detail="Neural embedding not found for this window")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get neural embedding: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get neural embedding: {e}")


@app.post("/test/predict")
async def test_prediction(test_features: Dict[str, Any]):
    """Test prediction with sample features"""
    try:
        # Generate test features if not provided
        if not test_features:
            test_features = {
                "band_power": {
                    "delta": np.random.rand(16).tolist(),
                    "theta": np.random.rand(16).tolist(),
                    "alpha": np.random.rand(16).tolist(),
                    "beta": np.random.rand(16).tolist(),
                    "gamma": np.random.rand(16).tolist()
                },
                "hjorth_parameters": {
                    "activity": np.random.rand(16).tolist(),
                    "mobility": np.random.rand(16).tolist(),
                    "complexity": np.random.rand(16).tolist()
                },
                "statistical_features": {
                    "mean": np.random.rand(16).tolist(),
                    "std": np.random.rand(16).tolist(),
                    "variance": np.random.rand(16).tolist(),
                    "skewness": np.random.rand(16).tolist(),
                    "kurtosis": np.random.rand(16).tolist(),
                    "rms": np.random.rand(16).tolist(),
                    "peak_to_peak": np.random.rand(16).tolist()
                },
                "connectivity_matrix": np.random.rand(16, 16).tolist()
            }

        # Create test inference request
        test_request = InferenceRequest(
            request_id=str(uuid.uuid4()),
            window_id=f"test_{uuid.uuid4()}",
            device_id="test_device",
            features=test_features,
            timestamp=datetime.now(),
            request_type="emotion_classification"
        )

        # Process test inference
        result = await predict_emotion(test_request)

        return {
            "test_result": "success",
            "request_id": result.request_id,
            "emotion_prediction": result.emotion_prediction.dict() if result.emotion_prediction else None,
            "confidence_score": result.confidence_score,
            "processing_latency_ms": result.processing_latency_ms,
            "model_version": result.model_version
        }

    except Exception as e:
        logger.error(f"Test prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Test prediction failed: {e}")


@app.get("/metrics")
async def get_metrics():
    """Get service metrics for monitoring"""
    try:
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "neural_model": await neural_model.get_metrics(),
            "model_server": await model_server.get_metrics(),
            "inference_engine": await inference_engine.get_metrics(),
            "redis_info": await redis_client.info(),
        }
        return metrics
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get metrics: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)