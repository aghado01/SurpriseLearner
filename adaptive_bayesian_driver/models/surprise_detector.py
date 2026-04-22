"""
Surprise detection for LC-NE inspired adaptive learning.

Reconstructed from:
- src/models/__pycache__/surprise.cpython-313.pyc  (SurpriseType, SurpriseMeter, AdaptiveSurpriseDetector)
- _wip_import/src/models/SurpriseDetector.py        (SurpriseDetector with adaptive thresholds)
"""

import numpy as np
from typing import Dict, List, Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SurpriseType(Enum):
    """Types of surprise detection methods."""
    CHI2 = "chi2"
    LATENT_KL = "latent_kl"
    MANIFOLD_DIST = "manifold_dist"
    RECONSTRUCTION = "reconstruction"
    KL_DIVERGENCE = "kl_divergence"
    PREDICTIVE = "predictive"


class SurpriseDetector:
    """
    LC-NE inspired surprise detection from reconstruction errors.

    Implements:
    - Phasic NE: Sudden deviations from baseline
    - Tonic NE: Overall uncertainty level
    - Adaptive baseline tracking
    - Adaptive thresholds modulated by context uncertainty and prediction confidence
    """

    def __init__(self, baseline_window: int = 20):
        self.baseline_window = baseline_window
        self.baseline_error: Optional[float] = None
        self.surprise_history: List[float] = []

    def adaptive_surprise_threshold(self, current_uncertainty: float,
                                    prediction_confidence: float,
                                    volatility_state: str) -> float:
        """
        Compute adaptive surprise threshold based on current epistemic state.

        Args:
            current_uncertainty: Context uncertainty from bayesian_learner
            prediction_confidence: Recent prediction accuracy
            volatility_state: Current environmental volatility level

        Returns:
            Adaptive threshold clipped to [0.1, 0.9].
        """
        base_threshold = 0.5
        uncertainty_modulation = 1.0 - current_uncertainty
        confidence_modulation = 1.0 - prediction_confidence
        volatility_modulation = self.get_volatility_factor(volatility_state)
        adaptive_threshold = (base_threshold *
                              uncertainty_modulation *
                              confidence_modulation *
                              volatility_modulation)
        return float(np.clip(adaptive_threshold, 0.1, 0.9))

    def get_volatility_factor(self, volatility_state: str) -> float:
        """Map volatility state label to a numeric modulation factor."""
        mapping = {'stable': 1.0, 'moderate': 0.8, 'volatile': 0.6}
        return mapping.get(volatility_state, 0.8)

    def _compute_base_surprise(self, current_error: float,
                               error_history: List[float]) -> float:
        """Compute baseline-normalised surprise."""
        if len(error_history) < 5:
            return 0.0
        recent_errors = error_history[-self.baseline_window:]
        self.baseline_error = float(np.mean(recent_errors))
        if self.baseline_error > 0:
            surprise = (current_error - self.baseline_error) / self.baseline_error
        else:
            surprise = 0.0
        return float(np.clip(surprise, -2.0, 2.0))

    def compute_surprise(self, current_error: float,
                         error_history: List[float],
                         context_uncertainty: Optional[float] = None,
                         prediction_confidence: Optional[float] = None) -> float:
        """
        Enhanced surprise computation with optional adaptive thresholds.

        Args:
            current_error: Current reconstruction error.
            error_history: Recent history of reconstruction errors.
            context_uncertainty: Optional; if given, modulates threshold.
            prediction_confidence: Optional; if given, modulates threshold.

        Returns:
            Surprise signal (float).
        """
        surprise = self._compute_base_surprise(current_error, error_history)

        if context_uncertainty is not None and prediction_confidence is not None:
            threshold = self.adaptive_surprise_threshold(
                context_uncertainty, prediction_confidence, "moderate"
            )
            surprise = surprise / max(threshold, 1e-6)

        self.surprise_history.append(surprise)
        return surprise

    def get_phasic_ne_signal(self, surprise: float) -> float:
        """Generate phasic NE signal (positive surprise only)."""
        return max(0.0, surprise)

    def get_tonic_ne_signal(self, context_uncertainty: float) -> float:
        """Generate tonic NE signal from context uncertainty."""
        return context_uncertainty

    def get_surprise_statistics(self) -> Dict:
        """Get surprise detection statistics."""
        if len(self.surprise_history) < 10:
            return {'mean_surprise': 0.0, 'surprise_variance': 0.0}
        return {
            'mean_surprise': float(np.mean(self.surprise_history)),
            'surprise_variance': float(np.var(self.surprise_history)),
            'recent_surprise_rate': float(
                np.mean([abs(s) > 0.5 for s in self.surprise_history[-20:]])
            ),
        }


class SurpriseMeter:
    """
    Multi-metric surprise meter supporting several detection methods.

    Reconstructed from src/models/__pycache__/surprise.cpython-313.pyc.
    Supports chi2, latent_kl, manifold_dist, reconstruction, and predictive modes.
    """

    def __init__(self, metrics: Optional[List[str]] = None,
                 mode: str = "reconstruction",
                 baseline_window: int = 50,
                 window_size: int = 20,
                 adaptive_threshold: bool = True):
        """
        Initialize surprise meter.

        Args:
            metrics: List of SurpriseType values to track.
            mode: Primary surprise metric to use.
            baseline_window: Window for baseline estimation.
            window_size: Rolling window for statistics.
            adaptive_threshold: Whether to use adaptive thresholds.
        """
        self.metrics = metrics or [SurpriseType.RECONSTRUCTION.value]
        self.mode = mode
        self.baseline_window = baseline_window
        self.window_size = window_size
        self.adaptive_threshold = adaptive_threshold

        self.surprise_history: List[float] = []
        self.baseline_history: List[float] = []

        logger.info("Initialized SurpriseMeter with metrics: %s", self.metrics)

    def compute(self, observation: np.ndarray,
                prediction: np.ndarray,
                innov: Optional[np.ndarray] = None,
                q_mu: Optional[np.ndarray] = None,
                q_logvar: Optional[np.ndarray] = None,
                x_recon: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Compute surprise signals using all configured metrics.

        Args:
            observation: Current observation.
            prediction: Model prediction.
            innov: Innovation vector (obs - predicted_obs).
            q_mu: Latent posterior mean.
            q_logvar: Latent posterior log-variance.
            x_recon: Reconstructed observation.

        Returns:
            Dictionary of metric name → surprise value.
        """
        results: Dict[str, float] = {}

        for metric in self.metrics:
            if metric == SurpriseType.CHI2.value or metric == "chi2":
                results['chi2'] = self._chi2_surprise(innov)
            elif metric in (SurpriseType.LATENT_KL.value, "latent_kl"):
                results['latent_kl'] = self._kl_divergence(q_mu, q_logvar)
            elif metric in (SurpriseType.MANIFOLD_DIST.value, "manifold_dist"):
                results['manifold_dist'] = self._manifold_distance(q_mu)
            elif metric in (SurpriseType.RECONSTRUCTION.value, "reconstruction"):
                results['reconstruction'] = self._reconstruction_error(x_recon, observation)
            elif metric in (SurpriseType.PREDICTIVE.value, "predictive"):
                results['predictive'] = self._predictive_surprise(observation, prediction)

        primary = results.get(self.mode, 0.0)
        self.surprise_history.append(primary)
        return results

    def _chi2_surprise(self, innovation: Optional[np.ndarray],
                       covariance: Optional[np.ndarray] = None) -> float:
        """Compute chi-squared surprise from innovation."""
        try:
            if innovation is None:
                return 0.0
            if covariance is not None:
                cov_inv = np.linalg.inv(covariance + 1e-6 * np.eye(len(covariance)))
                return float(innovation @ cov_inv @ innovation)
            return float(np.sum(innovation ** 2))
        except Exception as e:
            logger.warning("Chi2 computation failed: %s", e)
            return 0.0

    def _kl_divergence(self, q_mu: Optional[np.ndarray],
                       q_logvar: Optional[np.ndarray]) -> float:
        """Compute KL divergence of latent posterior from prior."""
        try:
            if q_mu is None or q_logvar is None:
                return 0.0
            return float(-0.5 * np.sum(1 + q_logvar - q_mu ** 2 - np.exp(q_logvar)))
        except Exception as e:
            logger.warning("KL divergence computation failed: %s", e)
            return 0.0

    def _manifold_distance(self, q_mu: Optional[np.ndarray]) -> float:
        """Compute manifold distance (Euclidean norm of latent mean)."""
        try:
            if q_mu is None:
                return 0.0
            return float(np.linalg.norm(q_mu))
        except Exception as e:
            logger.warning("Manifold distance computation failed: %s", e)
            return 0.0

    def _reconstruction_error(self, x_recon: Optional[np.ndarray],
                               observation: np.ndarray) -> float:
        """Compute reconstruction error."""
        try:
            if x_recon is None:
                return 0.0
            return float(np.linalg.norm(observation - x_recon))
        except Exception as e:
            logger.warning("Reconstruction error computation failed: %s", e)
            return 0.0

    def _predictive_surprise(self, observation: np.ndarray,
                              prediction: np.ndarray) -> float:
        """Compute predictive surprise."""
        return float(np.linalg.norm(observation - prediction))

    def get_statistics(self) -> Dict:
        """Get rolling statistics from surprise history."""
        if not self.surprise_history:
            return {'mean': 0.0, 'std': 0.0}
        window = self.surprise_history[-self.window_size:]
        return {
            'mean': float(np.mean(window)),
            'std': float(np.std(window)),
            'max': float(np.max(window)),
            'n_samples': len(self.surprise_history),
        }

    def reset(self) -> None:
        """Reset surprise meter state."""
        self.surprise_history.clear()
        self.baseline_history.clear()
        logger.debug("Reset surprise meter state")


class AdaptiveSurpriseDetector:
    """
    Adaptive multi-mode surprise detector.

    Reconstructed from src/models/__pycache__/surprise.cpython-313.pyc.
    Wraps SurpriseMeter with dynamic mode switching and failure handling.
    """

    def __init__(self, config: Dict, baseline_window: int = 50):
        """
        Initialize adaptive surprise detector.

        Args:
            config: Configuration dict.
            baseline_window: Window for baseline estimation.
        """
        self.config = config
        self.mode = SurpriseType.RECONSTRUCTION.value
        self.meter = SurpriseMeter(
            metrics=[m.value for m in SurpriseType],
            mode=self.mode,
            baseline_window=baseline_window,
            adaptive_threshold=True,
        )
        logger.info("Initialized AdaptiveSurpriseDetector")

    def switch_mode(self, new_mode: str) -> None:
        """Switch primary surprise mode."""
        self.mode = new_mode
        self.meter.mode = new_mode
        logger.info("Switched to surprise mode: %s", new_mode)

    def compute(self, observation: np.ndarray, prediction: np.ndarray,
                **kwargs) -> Dict[str, float]:
        """
        Compute surprise using current mode, with failure recovery.

        Args:
            observation: Current observation.
            prediction: Model prediction.
            **kwargs: Passed through to SurpriseMeter.compute().

        Returns:
            Dict of metric → surprise value.
        """
        try:
            return self.meter.compute(observation, prediction, **kwargs)
        except Exception as e:
            logger.warning("Surprise computation failed for %s: %s", self.mode, e)
            return {self.mode: 0.0}

    def get_statistics(self) -> Dict:
        """Get current surprise statistics."""
        return self.meter.get_statistics()

    def reset(self) -> None:
        """Reset detector state."""
        self.meter.reset()

