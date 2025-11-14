"""
Model Server

Handles model serving via TorchServe integration and model management.
"""

import asyncio
import os
import subprocess
from datetime import datetime
from typing import Dict, List, Optional, Any

from torchserve.model_loader import ModelLoader
from torchserve.model_server import ModelServer as TorchModelServer

from utils.logger import get_logger

logger = get_logger(__name__)


class ModelServer:
    """Manages model serving via TorchServe"""

    def __init__(self, neural_model):
        self.neural_model = neural_model
        self.is_running = False
        self.torchserve_process = None
        self.model_name = "cnn_lstm_emotion_classifier"
        self.model_version = "1.0.0"
        self.torchserve_config = {
            "models": {
                self.model_name: {
                    "1.0.0": "/models/cnn_lstm_v1.pt"
                }
            },
            "inference_address": "http://0.0.0.0:8080",
            "management_address": "http://0.0.0.0:8081",
            "number_of_netty_threads": 4,
            "job_queue_size": 1000,
            "batch_size": 1,
            "max_batch_delay": 100,
            "response_timeout": 300
        }

    async def start(self):
        """Start the model server"""
        try:
            if self.is_running:
                logger.warning("Model server is already running")
                return

            # Save the model in TorchServe format
            await self._prepare_torchserve_model()

            # Start TorchServe
            await self._start_torchserve()

            self.is_running = True
            logger.info("Model server started successfully")

        except Exception as e:
            logger.error(f"Failed to start model server: {e}")
            raise

    async def stop(self):
        """Stop the model server"""
        try:
            if not self.is_running:
                return

            if self.torchserve_process:
                self.torchserve_process.terminate()
                try:
                    await asyncio.wait_for(self.torchserve_process.wait(), timeout=10)
                except asyncio.TimeoutError:
                    self.torchserve_process.kill()
                    await self.torchserve_process.wait()

            self.is_running = False
            logger.info("Model server stopped")

        except Exception as e:
            logger.error(f"Error stopping model server: {e}")

    async def _prepare_torchserve_model(self):
        """Prepare model for TorchServe serving"""
        try:
            # Create TorchServe model archive
            model_store_path = "/models/torchserve"
            os.makedirs(model_store_path, exist_ok=True)

            # Save the model in TorchServe format
            model_file_path = os.path.join(model_store_path, f"{self.model_name}.pt")
            await self.neural_model.save_model(model_file_path)

            # Create model archive file (.mar)
            mar_file_path = os.path.join(model_store_path, f"{self.model_name}.mar")

            # Use torch-model-archiver to create .mar file
            cmd = [
                "torch-model-archiver",
                "--model-name", self.model_name,
                "--version", self.model_version,
                "--model-file", "core/neural_model.py",
                "--serialized-file", model_file_path,
                "--handler", "core/model_handler.py",
                "--export-path", model_store_path,
                "--force"
            ]

            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if result.returncode != 0:
                    logger.error(f"Error creating model archive: {result.stderr}")
                    # Fallback: continue without .mar file
                else:
                    logger.info("Model archive created successfully")
            except subprocess.TimeoutExpired:
                logger.error("Timeout creating model archive")
                # Continue without .mar file
            except FileNotFoundError:
                logger.warning("torch-model-archiver not found, continuing without .mar file")

        except Exception as e:
            logger.error(f"Error preparing TorchServe model: {e}")

    async def _start_torchserve(self):
        """Start TorchServe process"""
        try:
            # Create config file
            config_path = "/tmp/torchserve_config.properties"
            await self._create_torchserve_config(config_path)

            # Start TorchServe
            cmd = [
                "torchserve",
                "--start",
                "--model-store", "/models/torchserve",
                "--models", f"{self.model_name}={self.model_name}.mar",
                "--ts-config", config_path,
                "--foreground"
            ]

            # For debugging, also log to file
            log_file = open("/tmp/torchserve.log", "w")

            self.torchserve_process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT
            )

            # Wait a bit for TorchServe to start
            await asyncio.sleep(5)

            # Check if process is still running
            if self.torchserve_process.returncode is not None:
                logger.error("TorchServe failed to start")
                raise RuntimeError("TorchServe process exited immediately")

            logger.info("TorchServe started successfully")

        except Exception as e:
            logger.error(f"Error starting TorchServe: {e}")
            # Continue without TorchServe, use direct model inference
            logger.warning("Continuing without TorchServe, using direct model inference")

    async def _create_torchserve_config(self, config_path: str):
        """Create TorchServe configuration file"""
        try:
            config_content = f"""
inference_address={self.torchserve_config['inference_address']}
management_address={self.torchserve_config['management_address']}
number_of_netty_threads={self.torchserve_config['number_of_netty_threads']}
job_queue_size={self.torchserve_config['job_queue_size']}
batch_size={self.torchserve_config['batch_size']}
max_batch_delay={self.torchserve_config['max_batch_delay']}
response_timeout={self.torchserve_config['response_timeout']}
model_store=/models/torchserve
"""

            with open(config_path, 'w') as f:
                f.write(config_content)

        except Exception as e:
            logger.error(f"Error creating TorchServe config: {e}")

    async def get_status(self) -> Dict[str, Any]:
        """Get model server status"""
        try:
            if self.is_running and self.torchserve_process:
                # Check if process is still running
                if self.torchserve_process.returncode is not None:
                    self.is_running = False
                    return {
                        "status": "stopped",
                        "error": "Process exited unexpectedly"
                    }

                # Try to get TorchServe status via API
                try:
                    import aiohttp
                    async with aiohttp.ClientSession() as session:
                        async with session.get("http://localhost:8081/models") as response:
                            if response.status == 200:
                                models_info = await response.json()
                                return {
                                    "status": "running",
                                    "torchserve_status": "healthy",
                                    "loaded_models": models_info
                                }
                except Exception:
                    pass

            return {
                "status": "running" if self.is_running else "stopped",
                "torchserve_available": False,
                "direct_inference": True
            }

        except Exception as e:
            logger.error(f"Error getting model server status: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get model server metrics"""
        try:
            status = await self.get_status()

            metrics = {
                "server_status": status,
                "model_name": self.model_name,
                "model_version": self.model_version,
                "configuration": self.torchserve_config
            }

            # Try to get TorchServe metrics
            if status.get("torchserve_available"):
                try:
                    import aiohttp
                    async with aiohttp.ClientSession() as session:
                        async with session.get("http://localhost:8082/metrics") as response:
                            if response.status == 200:
                                metrics_text = await response.text()
                                metrics["torchserve_metrics"] = metrics_text
                except Exception as e:
                    logger.warning(f"Could not get TorchServe metrics: {e}")

            return metrics

        except Exception as e:
            logger.error(f"Error getting model server metrics: {e}")
            return {"error": str(e)}