"""
CNN-LSTM Emotion Classifier

Implements the CNN-LSTM architecture as specified in the planning document.
Three parallel CNN branches for different frequency patterns, followed by LSTM and dual output heads.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import json
import os

from models.prediction import EmotionPrediction, NeuralEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class CNNLSTMEmotionClassifier(nn.Module):
    """
    CNN-LSTM Emotion Classification Model

    Architecture as specified in planning:
    - Input: (16, 500) - 16 channels, 2 seconds @ 250Hz
    - 3 parallel CNN branches for different frequency patterns
    - Feature fusion and LSTM layer
    - Dual output heads: emotion classification and latent embedding
    """

    def __init__(
        self,
        input_channels: int = 16,
        input_length: int = 500,
        emotion_classes: int = 5,
        embedding_dim: int = 128,
        dropout_rate: float = 0.3
    ):
        super(CNNLSTMEmotionClassifier, self).__init__()

        self.input_channels = input_channels
        self.input_length = input_length
        self.emotion_classes = emotion_classes
        self.embedding_dim = embedding_dim

        # Emotion class labels
        self.emotion_labels = [
            "calm_focused",
            "stressed_overwhelmed",
            "anxious_ruminating",
            "fatigued_disengaged",
            "relaxed_mindful"
        ]

        # CNN Branch 1 - Temporal Patterns
        self.temporal_branch = nn.Sequential(
            # Conv1D(32, kernel=25, stride=5)
            nn.Conv1d(input_channels, 32, kernel_size=25, stride=5, padding=12),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # Conv1D(64, kernel=10, stride=2)
            nn.Conv1d(32, 64, kernel_size=10, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # MaxPool1D(pool_size=2)
            nn.MaxPool1d(kernel_size=2),
            # Output: (64, 11) for input (16, 500)
        )

        # CNN Branch 2 - Spatial Patterns
        self.spatial_branch = nn.Sequential(
            # Conv1D(32, kernel=50, stride=10)
            nn.Conv1d(input_channels, 32, kernel_size=50, stride=10, padding=20),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # Conv1D(64, kernel=20, stride=5)
            nn.Conv1d(32, 64, kernel_size=20, stride=5, padding=8),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # MaxPool1D(pool_size=2)
            nn.MaxPool1d(kernel_size=2),
            # Output: (64, 4) for input (16, 500)
        )

        # CNN Branch 3 - Fine Patterns
        self.fine_branch = nn.Sequential(
            # Conv1D(32, kernel=10, stride=2)
            nn.Conv1d(input_channels, 32, kernel_size=10, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # Conv1D(64, kernel=5, stride=1)
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout2d(dropout_rate),

            # MaxPool1D(pool_size=2)
            nn.MaxPool1d(kernel_size=2),
            # Output: (64, 238) for input (16, 500)
        )

        # Calculate the flattened size after concatenation
        # This will be computed dynamically in forward pass

        # Feature Fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(self._get_fusion_input_size(), 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            dropout=dropout_rate
        )

        # Dual Output Heads

        # 1. Emotion Classification Head
        self.emotion_classifier = nn.Sequential(
            nn.Linear(128, emotion_classes),
            nn.Softmax(dim=-1)
        )

        # 2. Latent Embedding Head
        self.embedding_head = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.Tanh()
        )

        # Initialize weights
        self._initialize_weights()

        # Model metadata
        self.model_version = "1.0.0"
        self.is_initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Performance metrics
        self.inference_stats = {
            "total_inferences": 0,
            "total_latency_ms": 0.0,
            "average_latency_ms": 0.0,
            "last_inference_time": None
        }

    def _get_fusion_input_size(self) -> int:
        """Calculate the input size for feature fusion layer"""
        with torch.no_grad():
            # Create dummy input
            dummy_input = torch.zeros(1, self.input_channels, self.input_length)

            # Pass through branches
            temporal_out = self.temporal_branch(dummy_input)
            spatial_out = self.spatial_branch(dummy_input)
            fine_out = self.fine_branch(dummy_input)

            # Flatten and concatenate
            temporal_flat = temporal_out.view(temporal_out.size(0), -1)
            spatial_flat = spatial_out.view(spatial_out.size(0), -1)
            fine_flat = fine_out.view(fine_out.size(0), -1)

            concatenated = torch.cat([temporal_flat, spatial_flat, fine_flat], dim=1)
            return concatenated.size(1)

    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch_size, channels, length)

        Returns:
            Tuple of (emotion_logits, embedding)
        """
        # Ensure input is in correct format
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension

        # Pass through three CNN branches
        temporal_features = self.temporal_branch(x)
        spatial_features = self.spatial_branch(x)
        fine_features = self.fine_branch(x)

        # Flatten and concatenate features
        temporal_flat = temporal_features.view(temporal_features.size(0), -1)
        spatial_flat = spatial_features.view(spatial_features.size(0), -1)
        fine_flat = fine_features.view(fine_features.size(0), -1)

        # Feature fusion
        concatenated = torch.cat([temporal_flat, spatial_flat, fine_flat], dim=1)
        fused_features = self.feature_fusion(concatenated)

        # Prepare for LSTM (add sequence dimension)
        lstm_input = fused_features.unsqueeze(1)  # (batch_size, 1, 256)

        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(lstm_input)

        # Get final hidden state
        final_hidden = hidden.squeeze(0)  # (batch_size, 128)

        # Dual outputs
        emotion_logits = self.emotion_classifier(final_hidden)
        embedding = self.embedding_head(final_hidden)

        return emotion_logits, embedding

    def predict(self, features: Dict[str, Any]) -> Tuple[EmotionPrediction, NeuralEmbedding]:
        """
        Make prediction from extracted features

        Args:
            features: Dictionary containing extracted EEG features

        Returns:
            Tuple of (emotion_prediction, neural_embedding)
        """
        start_time = time.time()

        try:
            # Convert features to tensor
            input_tensor = self._features_to_tensor(features)
            input_tensor = input_tensor.to(self.device)

            # Set model to evaluation mode
            self.eval()

            # Make prediction
            with torch.no_grad():
                emotion_probs, embedding = self.forward(input_tensor)

                # Convert to numpy
                emotion_probs_np = emotion_probs.cpu().numpy()[0]
                embedding_np = embedding.cpu().numpy()[0]

            # Create emotion prediction
            predicted_class_idx = np.argmax(emotion_probs_np)
            predicted_emotion = self.emotion_labels[predicted_class_idx]
            confidence = float(emotion_probs_np[predicted_class_idx])

            emotion_prediction = EmotionPrediction(
                window_id="",  # Will be filled by inference engine
                timestamp=datetime.now(),
                device_id="",   # Will be filled by inference engine
                predicted_emotion=predicted_emotion,
                confidence_score=confidence,
                class_probabilities={
                    self.emotion_labels[i]: float(emotion_probs_np[i])
                    for i in range(len(self.emotion_labels))
                },
                model_version=self.model_version
            )

            # Create neural embedding
            neural_embedding = NeuralEmbedding(
                window_id="",  # Will be filled by inference engine
                timestamp=datetime.now(),
                device_id="",   # Will be filled by inference engine
                embedding_vector=embedding_np.tolist(),
                embedding_dimension=self.embedding_dim,
                model_version=self.model_version
            )

            # Update statistics
            latency_ms = (time.time() - start_time) * 1000
            self._update_stats(latency_ms)

            return emotion_prediction, neural_embedding

        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            raise

    def _features_to_tensor(self, features: Dict[str, Any]) -> torch.Tensor:
        """Convert extracted features to input tensor"""
        try:
            # Combine all features into a single tensor
            feature_vectors = []

            # Band power features (16 channels x 5 bands = 80 features)
            if "band_power" in features:
                band_power = features["band_power"]
                for band in ["delta", "theta", "alpha", "beta", "gamma"]:
                    if band in band_power:
                        feature_vectors.extend(band_power[band])
                    else:
                        feature_vectors.extend([0.0] * 16)  # Padding

            # Hjorth parameters (16 channels x 3 params = 48 features)
            if "hjorth_parameters" in features:
                hjorth = features["hjorth_parameters"]
                for param in ["activity", "mobility", "complexity"]:
                    if param in hjorth:
                        feature_vectors.extend(hjorth[param])
                    else:
                        feature_vectors.extend([0.0] * 16)  # Padding

            # Statistical features (16 channels x 7 stats = 112 features)
            if "statistical_features" in features:
                stats = features["statistical_features"]
                for stat in ["mean", "std", "variance", "skewness", "kurtosis", "rms", "peak_to_peak"]:
                    if stat in stats:
                        feature_vectors.extend(stats[stat])
                    else:
                        feature_vectors.extend([0.0] * 16)  # Padding

            # Connectivity features (16x16 matrix flattened = 256 features)
            if "connectivity_matrix" in features:
                connectivity = features["connectivity_matrix"]
                if isinstance(connectivity, list) and len(connectivity) == 16:
                    for row in connectivity:
                        if isinstance(row, list) and len(row) == 16:
                            feature_vectors.extend(row)
                        else:
                            feature_vectors.extend([0.0] * 16)  # Padding
                else:
                    feature_vectors.extend([0.0] * 256)  # Padding
            else:
                feature_vectors.extend([0.0] * 256)  # Padding

            # Convert to numpy array and then to tensor
            feature_array = np.array(feature_vectors, dtype=np.float32)

            # If we don't have enough features, pad with zeros
            target_size = self.input_channels * self.input_length  # 16 * 500 = 8000
            if len(feature_array) < target_size:
                feature_array = np.pad(feature_array, (0, target_size - len(feature_array)))
            elif len(feature_array) > target_size:
                feature_array = feature_array[:target_size]

            # Reshape to (channels, length)
            input_tensor = torch.from_numpy(feature_array).view(
                self.input_channels, self.input_length
            )

            return input_tensor

        except Exception as e:
            logger.error(f"Error converting features to tensor: {e}")
            # Return zero tensor as fallback
            return torch.zeros(self.input_channels, self.input_length)

    def _update_stats(self, latency_ms: float):
        """Update inference statistics"""
        self.inference_stats["total_inferences"] += 1
        self.inference_stats["total_latency_ms"] += latency_ms

        total = self.inference_stats["total_inferences"]
        self.inference_stats["average_latency_ms"] = (
            self.inference_stats["total_latency_ms"] / total
        )
        self.inference_stats["last_inference_time"] = datetime.now()

    async def initialize(self):
        """Initialize the model"""
        try:
            # Load pretrained weights if available
            model_path = "/models/cnn_lstm_v1.pt"
            if os.path.exists(model_path):
                await self.load_model(model_path)
                logger.info("Loaded pretrained model weights")
            else:
                logger.warning("No pretrained model found, using randomly initialized weights")
                # Create a simple initial model
                self._create_simple_model()

            self.is_initialized = True
            logger.info("Neural model initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize neural model: {e}")
            raise

    def _create_simple_model(self):
        """Create a simple initial model for testing"""
        logger.info("Creating simple initial model")
        # Model is already initialized with random weights
        pass

    async def load_model(self, model_path: str) -> bool:
        """Load model weights from file"""
        try:
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)

                # Handle different checkpoint formats
                if "model_state_dict" in checkpoint:
                    self.load_state_dict(checkpoint["model_state_dict"])
                    self.model_version = checkpoint.get("version", "1.0.0")
                else:
                    self.load_state_dict(checkpoint)

                logger.info(f"Model loaded from {model_path}")
                return True
            else:
                logger.error(f"Model file not found: {model_path}")
                return False

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False

    async def save_model(self, model_path: str) -> bool:
        """Save model weights to file"""
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            checkpoint = {
                "model_state_dict": self.state_dict(),
                "model_config": {
                    "input_channels": self.input_channels,
                    "input_length": self.input_length,
                    "emotion_classes": self.emotion_classes,
                    "embedding_dim": self.embedding_dim
                },
                "emotion_labels": self.emotion_labels,
                "version": self.model_version,
                "timestamp": datetime.now().isoformat()
            }

            torch.save(checkpoint, model_path)
            logger.info(f"Model saved to {model_path}")
            return True

        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False

    async def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_type": "CNN-LSTM Emotion Classifier",
            "version": self.model_version,
            "input_shape": (self.input_channels, self.input_length),
            "emotion_classes": self.emotion_classes,
            "emotion_labels": self.emotion_labels,
            "embedding_dimension": self.embedding_dim,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": str(self.device),
            "is_initialized": self.is_initialized,
            "architecture": {
                "cnn_branches": {
                    "temporal": "Conv1D(32,25,5) -> Conv1D(64,10,2) -> MaxPool(2)",
                    "spatial": "Conv1D(32,50,10) -> Conv1D(64,20,5) -> MaxPool(2)",
                    "fine": "Conv1D(32,10,2) -> Conv1D(64,5,1) -> MaxPool(2)"
                },
                "lstm": "LSTM(128)",
                "outputs": {
                    "emotion_classification": f"Linear({self.emotion_classes}) -> Softmax",
                    "embedding": f"Linear({self.embedding_dim}) -> Tanh"
                }
            }
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get model performance metrics"""
        return {
            "inference_statistics": self.inference_stats,
            "model_info": await self.get_model_info(),
            "device_info": {
                "device": str(self.device),
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
            }
        }