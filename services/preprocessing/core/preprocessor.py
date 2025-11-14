"""
EEG Signal Preprocessor

Implements the complete EEG preprocessing pipeline including filtering,
artifact removal, segmentation, and feature extraction.
"""

import asyncio
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import mne
from mne import filter
from scipy import signal
from scipy.stats import skew, kurtosis
import pywt
from sklearn.preprocessing import StandardScaler

from models.eeg_window import EEGWindow, ProcessingResult
from models.features import EEGFeatures
from utils.logger import get_logger

logger = get_logger(__name__)


class EEGPreprocessor:
    """Main EEG preprocessor implementing the full pipeline"""

    def __init__(self):
        self.config = {
            # Filtering parameters
            "notch_freq": 50.0,  # or 60Hz for US
            "notch_width": 1.0,
            "bandpass_low": 0.5,
            "bandpass_high": 45.0,
            "bandpass_order": 4,
            "filter_method": "iir",  # 'iir' or 'fir'

            # Artifact removal parameters
            "artifact_removal": {
                "ocular_enabled": True,
                "muscle_enabled": True,
                "motion_enabled": True,
                "bad_channel_threshold": 0.3,
                "artifact_threshold": 3.0
            },

            # Segmentation parameters
            "window_length": 2.0,  # seconds
            "overlap": 0.5,  # 50% overlap
            "window_function": "hamming",

            # Feature extraction parameters
            "features": {
                "band_power": True,
                "hjorth": True,
                "statistical": True,
                "connectivity": True,
                "frequency_bands": {
                    "delta": (0.5, 4),
                    "theta": (4, 8),
                    "alpha": (8, 13),
                    "beta": (13, 30),
                    "gamma": (30, 45)
                }
            }
        }

        self.scaler = StandardScaler()
        self.is_initialized = False
        self.processing_stats = {
            "total_windows_processed": 0,
            "total_artifacts_detected": 0,
            "average_processing_time": 0.0,
            "last_processing_time": None
        }

    async def initialize(self):
        """Initialize the preprocessor"""
        try:
            # Initialize MNE configuration (suppress warnings)
            mne.set_log_level('WARNING')

            # Pre-compute filter coefficients
            await self._setup_filters()

            self.is_initialized = True
            logger.info("EEG Preprocessor initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize preprocessor: {e}")
            raise

    async def _setup_filters(self):
        """Setup and pre-compute filter coefficients"""
        try:
            # Notch filter coefficients
            self.notch_b, self.notch_a = signal.iirnotch(
                w0=self.config["notch_freq"],
                Q=self.config["notch_freq"] / self.config["notch_width"],
                fs=self.config.get("default_sampling_rate", 250)
            )

            # Bandpass filter coefficients
            nyquist = self.config.get("default_sampling_rate", 250) / 2
            low = self.config["bandpass_low"] / nyquist
            high = self.config["bandpass_high"] / nyquist

            self.bandpass_b, self.bandpass_a = signal.butter(
                N=self.config["bandpass_order"],
                Wn=[low, high],
                btype='band',
                analog=False
            )

            logger.info("Filter coefficients computed successfully")

        except Exception as e:
            logger.error(f"Failed to setup filters: {e}")
            raise

    async def process_window(self, eeg_window: EEGWindow) -> ProcessingResult:
        """Process a single EEG window through the complete pipeline"""
        start_time = time.time()

        try:
            if not self.is_initialized:
                await self.initialize()

            # Convert to numpy array
            data = np.array(eeg_window.data, dtype=np.float64)
            channels = eeg_window.channels
            sampling_rate = eeg_window.sampling_rate

            # Step 1: Channel validation and bad channel detection
            data, bad_channels = await self._validate_channels(data, channels)

            # Step 2: Filtering
            filtered_data = await self._filter_data(data, sampling_rate)

            # Step 3: Artifact removal
            clean_data, artifact_flags = await self._remove_artifacts(filtered_data, sampling_rate)

            # Step 4: Feature extraction
            features = await self._extract_features(clean_data, sampling_rate, channels)

            # Step 5: Signal quality assessment
            signal_quality = await self._assess_signal_quality(clean_data, bad_channels)

            # Calculate processing latency
            processing_latency = (time.time() - start_time) * 1000  # Convert to ms

            # Update statistics
            await self._update_statistics(processing_latency, artifact_flags)

            # Create processed EEG window
            processed_window = EEGWindow(
                window_id=eeg_window.window_id,
                timestamp=eeg_window.timestamp,
                device_id=eeg_window.device_id,
                duration_seconds=eeg_window.duration_seconds,
                sampling_rate=eeg_window.sampling_rate,
                channels=channels,
                data=clean_data.tolist(),
                artifact_flags=artifact_flags,
                signal_quality=signal_quality
            )

            # Determine processing status
            processing_status = "success"
            if any(artifact_flags.values()):
                processing_status = "artifacts_detected"
            if len(bad_channels) > len(channels) * 0.3:
                processing_status = "poor_quality"

            result = ProcessingResult(
                window_id=eeg_window.window_id,
                device_id=eeg_window.device_id,
                timestamp=eeg_window.timestamp,
                processing_status=processing_status,
                eeg_data=processed_window,
                features=features,
                artifact_flags=artifact_flags,
                signal_quality=signal_quality,
                processing_latency_ms=processing_latency,
                metadata={
                    "bad_channels": bad_channels,
                    "filter_settings": {
                        "notch_freq": self.config["notch_freq"],
                        "bandpass_range": (self.config["bandpass_low"], self.config["bandpass_high"])
                    }
                }
            )

            logger.debug(f"Processed window {eeg_window.window_id} in {processing_latency:.2f}ms")
            return result

        except Exception as e:
            logger.error(f"Error processing window {eeg_window.window_id}: {e}")
            processing_latency = (time.time() - start_time) * 1000

            return ProcessingResult(
                window_id=eeg_window.window_id,
                device_id=eeg_window.device_id,
                timestamp=eeg_window.timestamp,
                processing_status="error",
                eeg_data=eeg_window,
                features=None,
                artifact_flags={},
                signal_quality={},
                processing_latency_ms=processing_latency,
                metadata={"error": str(e)}
            )

    async def _validate_channels(self, data: np.ndarray, channels: List[str]) -> Tuple[np.ndarray, List[str]]:
        """Validate channels and detect bad channels"""
        try:
            bad_channels = []

            # Check for disconnected electrodes (flat lines, extreme values)
            for i, channel in enumerate(channels):
                channel_data = data[i, :]

                # Check for flat line (very low variance)
                if np.var(channel_data) < 1e-10:
                    bad_channels.append(channel)
                    continue

                # Check for extreme values (saturation)
                if np.any(np.abs(channel_data) > 1e6):
                    bad_channels.append(channel)
                    continue

                # Check for excessive noise (very high variance)
                if np.var(channel_data) > 1e6:
                    bad_channels.append(channel)

            # Interpolate bad channels if possible
            if bad_channels and len(bad_channels) < len(channels):
                data = await self._interpolate_bad_channels(data, channels, bad_channels)

            return data, bad_channels

        except Exception as e:
            logger.error(f"Error in channel validation: {e}")
            return data, []

    async def _interpolate_bad_channels(self, data: np.ndarray, channels: List[str], bad_channels: List[str]) -> np.ndarray:
        """Interpolate bad channels using neighboring good channels"""
        try:
            for bad_channel in bad_channels:
                if bad_channel not in channels:
                    continue

                bad_idx = channels.index(bad_channel)
                good_indices = [i for i, ch in enumerate(channels) if ch not in bad_channels]

                if good_indices:
                    # Simple linear interpolation using neighboring channels
                    interpolated = np.mean(data[good_indices, :], axis=0)
                    data[bad_idx, :] = interpolated

            return data

        except Exception as e:
            logger.error(f"Error interpolating bad channels: {e}")
            return data

    async def _filter_data(self, data: np.ndarray, sampling_rate: int) -> np.ndarray:
        """Apply notch and bandpass filters"""
        try:
            # Apply notch filter (zero-phase to prevent distortion)
            filtered_data = signal.filtfilt(self.notch_b, self.notch_a, data, axis=1)

            # Apply bandpass filter (zero-phase)
            filtered_data = signal.filtfilt(self.bandpass_b, self.bandpass_a, filtered_data, axis=1)

            return filtered_data

        except Exception as e:
            logger.error(f"Error in filtering: {e}")
            return data

    async def _remove_artifacts(self, data: np.ndarray, sampling_rate: int) -> Tuple[np.ndarray, Dict[str, bool]]:
        """Remove physiological artifacts"""
        try:
            artifact_flags = {
                "ocular": False,
                "muscle": False,
                "motion": False
            }

            clean_data = data.copy()

            # Ocular artifact detection and removal
            if self.config["artifact_removal"]["ocular_enabled"]:
                clean_data, ocular_detected = await self._remove_ocular_artifacts(clean_data, sampling_rate)
                artifact_flags["ocular"] = ocular_detected

            # Muscle artifact detection and removal
            if self.config["artifact_removal"]["muscle_enabled"]:
                clean_data, muscle_detected = await self._remove_muscle_artifacts(clean_data, sampling_rate)
                artifact_flags["muscle"] = muscle_detected

            # Motion artifact detection
            if self.config["artifact_removal"]["motion_enabled"]:
                motion_detected = await self._detect_motion_artifacts(clean_data, sampling_rate)
                artifact_flags["motion"] = motion_detected

            return clean_data, artifact_flags

        except Exception as e:
            logger.error(f"Error in artifact removal: {e}")
            return data, {"ocular": False, "muscle": False, "motion": False}

    async def _remove_ocular_artifacts(self, data: np.ndarray, sampling_rate: int) -> Tuple[np.ndarray, bool]:
        """Remove ocular (eye blink) artifacts using ICA or regression"""
        try:
            # Simple threshold-based detection for eye blinks
            # In a production system, this would use ICA or more sophisticated methods

            frontal_channels = [0, 1, 2, 3]  # Assuming first few channels are frontal
            artifact_detected = False

            for ch_idx in frontal_channels:
                if ch_idx < data.shape[0]:
                    channel_data = data[ch_idx, :]

                    # Detect high-amplitude, slow waves characteristic of eye blinks
                    amplitude = np.max(np.abs(channel_data))
                    if amplitude > self.config["artifact_removal"]["artifact_threshold"] * 100:
                        artifact_detected = True

                        # Simple artifact suppression (in production, use ICA)
                        threshold = self.config["artifact_removal"]["artifact_threshold"] * 50
                        data[ch_idx, :] = np.where(
                            np.abs(channel_data) > threshold,
                            threshold * np.sign(channel_data),
                            channel_data
                        )

            return data, artifact_detected

        except Exception as e:
            logger.error(f"Error in ocular artifact removal: {e}")
            return data, False

    async def _remove_muscle_artifacts(self, data: np.ndarray, sampling_rate: int) -> Tuple[np.ndarray, bool]:
        """Remove muscle artifacts using wavelet denoising"""
        try:
            artifact_detected = False

            # Check for high-frequency muscle activity
            for ch_idx in range(data.shape[0]):
                channel_data = data[ch_idx, :]

                # High-frequency power ratio (30-45Hz vs 0.5-30Hz)
                freqs, psd = signal.welch(channel_data, fs=sampling_rate, nperseg=min(256, len(channel_data)))

                # Find frequency bands
                hf_band = (freqs >= 30) & (freqs <= 45)
                lf_band = (freqs >= 0.5) & (freqs <= 30)

                if np.any(hf_band) and np.any(lf_band):
                    hf_power = np.mean(psd[hf_band])
                    lf_power = np.mean(psd[lf_band])

                    if lf_power > 0:
                        hf_ratio = hf_power / lf_power
                        if hf_ratio > 0.5:  # High-frequency content
                            artifact_detected = True

            # Apply wavelet denoising if artifacts detected
            if artifact_detected:
                for ch_idx in range(data.shape[0]):
                    data[ch_idx, :] = await self._wavelet_denoise(data[ch_idx, :])

            return data, artifact_detected

        except Exception as e:
            logger.error(f"Error in muscle artifact removal: {e}")
            return data, False

    async def _wavelet_denoise(self, signal_data: np.ndarray) -> np.ndarray:
        """Apply wavelet denoising to signal"""
        try:
            # Use Daubechies wavelet for denoising
            wavelet = 'db4'
            coeffs = pywt.wavedec(signal_data, wavelet, level=4)

            # Estimate noise level from the finest scale coefficients
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745

            # Apply soft thresholding
            threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
            coeffs_thresh = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]

            # Reconstruct signal
            denoised = pywt.waverec(coeffs_thresh, wavelet)

            # Ensure same length as original
            if len(denoised) != len(signal_data):
                denoised = denoised[:len(signal_data)]

            return denoised

        except Exception as e:
            logger.error(f"Error in wavelet denoising: {e}")
            return signal_data

    async def _detect_motion_artifacts(self, data: np.ndarray, sampling_rate: int) -> bool:
        """Detect motion artifacts based on signal characteristics"""
        try:
            # Motion artifacts typically cause sudden, large amplitude changes
            for ch_idx in range(data.shape[0]):
                channel_data = data[ch_idx, :]

                # Compute derivative to detect sudden changes
                diff = np.diff(channel_data)
                max_change = np.max(np.abs(diff))

                # Threshold for motion detection
                motion_threshold = self.config["artifact_removal"]["artifact_threshold"] * 200

                if max_change > motion_threshold:
                    return True

            return False

        except Exception as e:
            logger.error(f"Error in motion artifact detection: {e}")
            return False

    async def _extract_features(self, data: np.ndarray, sampling_rate: int, channels: List[str]) -> EEGFeatures:
        """Extract features from preprocessed EEG data"""
        try:
            features = EEGFeatures(
                window_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                device_id="",
                channel_names=channels,
                sampling_rate=sampling_rate
            )

            # Band power features
            if self.config["features"]["band_power"]:
                features.band_power = await self._extract_band_power(data, sampling_rate)

            # Hjorth parameters
            if self.config["features"]["hjorth"]:
                features.hjorth_parameters = await self._extract_hjorth_parameters(data)

            # Statistical features
            if self.config["features"]["statistical"]:
                features.statistical_features = await self._extract_statistical_features(data)

            # Connectivity features
            if self.config["features"]["connectivity"]:
                features.connectivity_matrix = await self._extract_connectivity_features(data, sampling_rate)

            return features

        except Exception as e:
            logger.error(f"Error in feature extraction: {e}")
            return EEGFeatures(
                window_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                device_id="",
                channel_names=channels,
                sampling_rate=sampling_rate
            )

    async def _extract_band_power(self, data: np.ndarray, sampling_rate: int) -> Dict[str, List[float]]:
        """Extract band power features for each channel"""
        try:
            band_powers = {}
            freq_bands = self.config["features"]["frequency_bands"]

            for ch_idx in range(data.shape[0]):
                channel_data = data[ch_idx, :]
                channel_powers = {}

                # Compute power spectral density
                freqs, psd = signal.welch(channel_data, fs=sampling_rate, nperseg=min(256, len(channel_data)))

                for band_name, (low_freq, high_freq) in freq_bands.items():
                    # Find frequency indices
                    band_mask = (freqs >= low_freq) & (freqs <= high_freq)

                    if np.any(band_mask):
                        # Calculate average power in the band
                        band_power = np.mean(psd[band_mask])
                        channel_powers[band_name] = band_power
                    else:
                        channel_powers[band_name] = 0.0

                # Store channel powers
                for band_name, power in channel_powers.items():
                    if band_name not in band_powers:
                        band_powers[band_name] = []
                    band_powers[band_name].append(power)

            return band_powers

        except Exception as e:
            logger.error(f"Error extracting band power: {e}")
            return {}

    async def _extract_hjorth_parameters(self, data: np.ndarray) -> Dict[str, List[float]]:
        """Extract Hjorth parameters (activity, mobility, complexity)"""
        try:
            hjorth_params = {"activity": [], "mobility": [], "complexity": []}

            for ch_idx in range(data.shape[0]):
                channel_data = data[ch_idx, :]

                # Activity (variance)
                activity = np.var(channel_data)

                # Mobility (sqrt of variance of first derivative divided by variance of signal)
                first_derivative = np.diff(channel_data)
                mobility = np.sqrt(np.var(first_derivative) / activity) if activity > 0 else 0.0

                # Complexity (mobility of first derivative divided by mobility)
                second_derivative = np.diff(first_derivative)
                if mobility > 0:
                    complexity = np.sqrt(np.var(second_derivative) / np.var(first_derivative)) / mobility
                else:
                    complexity = 0.0

                hjorth_params["activity"].append(activity)
                hjorth_params["mobility"].append(mobility)
                hjorth_params["complexity"].append(complexity)

            return hjorth_params

        except Exception as e:
            logger.error(f"Error extracting Hjorth parameters: {e}")
            return {"activity": [], "mobility": [], "complexity": []}

    async def _extract_statistical_features(self, data: np.ndarray) -> Dict[str, List[float]]:
        """Extract statistical features"""
        try:
            stats = {
                "mean": [],
                "std": [],
                "variance": [],
                "skewness": [],
                "kurtosis": [],
                "rms": [],
                "peak_to_peak": []
            }

            for ch_idx in range(data.shape[0]):
                channel_data = data[ch_idx, :]

                stats["mean"].append(np.mean(channel_data))
                stats["std"].append(np.std(channel_data))
                stats["variance"].append(np.var(channel_data))
                stats["skewness"].append(skew(channel_data))
                stats["kurtosis"].append(kurtosis(channel_data))
                stats["rms"].append(np.sqrt(np.mean(channel_data**2)))
                stats["peak_to_peak"].append(np.ptp(channel_data))

            return stats

        except Exception as e:
            logger.error(f"Error extracting statistical features: {e}")
            return {}

    async def _extract_connectivity_features(self, data: np.ndarray, sampling_rate: int) -> List[List[float]]:
        """Extract connectivity features (coherence between channels)"""
        try:
            n_channels = data.shape[0]
            connectivity_matrix = np.zeros((n_channels, n_channels))

            # Compute coherence between all channel pairs
            for i in range(n_channels):
                for j in range(i, n_channels):
                    if i != j:
                        # Compute coherence
                        freqs, Cxy = signal.coherence(
                            data[i, :], data[j, :], fs=sampling_rate, nperseg=min(256, data.shape[1])
                        )

                        # Average coherence in relevant frequency bands (8-30 Hz)
                        freq_mask = (freqs >= 8) & (freqs <= 30)
                        if np.any(freq_mask):
                            avg_coherence = np.mean(Cxy[freq_mask])
                        else:
                            avg_coherence = 0.0

                        connectivity_matrix[i, j] = avg_coherence
                        connectivity_matrix[j, i] = avg_coherence
                    else:
                        connectivity_matrix[i, j] = 1.0

            return connectivity_matrix.tolist()

        except Exception as e:
            logger.error(f"Error extracting connectivity features: {e}")
            return []

    async def _assess_signal_quality(self, data: np.ndarray, bad_channels: List[str]) -> Dict[str, float]:
        """Assess signal quality for each channel"""
        try:
            n_channels = data.shape[0]
            quality_scores = {}

            for ch_idx in range(n_channels):
                channel_data = data[ch_idx, :]

                # Start with perfect quality
                quality = 1.0

                # Reduce quality based on variance
                variance = np.var(channel_data)
                if variance < 1e-6:  # Very low variance (flat line)
                    quality *= 0.1
                elif variance > 1e4:  # Very high variance (noisy)
                    quality *= 0.7

                # Reduce quality based on amplitude
                max_amplitude = np.max(np.abs(channel_data))
                if max_amplitude > 1e5:  # Saturated signal
                    quality *= 0.5
                elif max_amplitude < 1e-3:  # Very weak signal
                    quality *= 0.8

                # Reduce quality if channel was marked as bad
                # (This would be populated from channel validation)
                quality = max(0.0, quality)

                quality_scores[f"channel_{ch_idx}"] = quality

            return quality_scores

        except Exception as e:
            logger.error(f"Error assessing signal quality: {e}")
            return {}

    async def _update_statistics(self, processing_time: float, artifact_flags: Dict[str, bool]):
        """Update processing statistics"""
        try:
            self.processing_stats["total_windows_processed"] += 1

            if any(artifact_flags.values()):
                self.processing_stats["total_artifacts_detected"] += 1

            # Update average processing time
            total_processed = self.processing_stats["total_windows_processed"]
            current_avg = self.processing_stats["average_processing_time"]
            self.processing_stats["average_processing_time"] = (
                (current_avg * (total_processed - 1) + processing_time) / total_processed
            )

            self.processing_stats["last_processing_time"] = datetime.now()

        except Exception as e:
            logger.error(f"Error updating statistics: {e}")

    async def update_config(self, new_config: Dict[str, Any]) -> bool:
        """Update preprocessing configuration"""
        try:
            # Validate configuration
            if "frequency_bands" in new_config:
                bands = new_config["frequency_bands"]
                for band_name, (low, high) in bands.items():
                    if low >= high:
                        raise ValueError(f"Invalid frequency band {band_name}: {low}-{high}")

            # Update configuration
            self.config.update(new_config)

            # Reinitialize filters if filter settings changed
            if any(key in new_config for key in ["notch_freq", "bandpass_low", "bandpass_high"]):
                await self._setup_filters()

            logger.info("Configuration updated successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to update configuration: {e}")
            return False

    async def get_config(self) -> Dict[str, Any]:
        """Get current configuration"""
        return self.config.copy()

    async def get_status(self) -> Dict[str, Any]:
        """Get preprocessor status"""
        return {
            "initialized": self.is_initialized,
            "statistics": self.processing_stats,
            "config_summary": {
                "notch_freq": self.config["notch_freq"],
                "bandpass_range": (self.config["bandpass_low"], self.config["bandpass_high"]),
                "window_length": self.config["window_length"],
                "features_enabled": self.config["features"]
            }
        }

    async def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics"""
        return {
            "processing_statistics": self.processing_stats,
            "configuration": self.config,
            "is_healthy": self.is_initialized
        }