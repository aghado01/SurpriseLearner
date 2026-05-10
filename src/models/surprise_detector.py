"""
Surprise detection for LC-NE inspired adaptive learning.

Reconstructed from:
- src/models/__pycache__/surprise.cpython-313.pyc  (SurpriseType, SurpriseMeter, AdaptiveSurpriseDetector)
- _wip_import/src/models/SurpriseDetector.py        (SurpriseDetector with adaptive thresholds)
"""

import logging
from enum import Enum

import numpy as np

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
        self.baseline_error: float | None = None
        self.surprise_history: list[float] = []

    def adaptive_surprise_threshold(
        self,
        current_uncertainty: float,
        prediction_confidence: float,
        volatility_state: str,
    ) -> float:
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
        adaptive_threshold = (
            base_threshold
            * uncertainty_modulation
            * confidence_modulation
            * volatility_modulation
        )
        return float(np.clip(adaptive_threshold, 0.1, 0.9))

    def get_volatility_factor(self, volatility_state: str) -> float:
        """Map volatility state label to a numeric modulation factor."""
        mapping = {"stable": 1.0, "moderate": 0.8, "volatile": 0.6}
        return mapping.get(volatility_state, 0.8)

    def _compute_base_surprise(
        self, current_error: float, error_history: list[float]
    ) -> float:
        """Compute baseline-normalised surprise."""
        if len(error_history) < 5:
            return 0.0
        recent_errors = error_history[-self.baseline_window :]
        self.baseline_error = float(np.mean(recent_errors))
        if self.baseline_error > 0:
            surprise = (current_error - self.baseline_error) / self.baseline_error
        else:
            surprise = 0.0
        return float(np.clip(surprise, -2.0, 2.0))

    def compute_surprise(
        self,
        current_error: float,
        error_history: list[float],
        context_uncertainty: float | None = None,
        prediction_confidence: float | None = None,
    ) -> float:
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

    def get_surprise_statistics(self) -> dict:
        """Get surprise detection statistics."""
        if len(self.surprise_history) < 10:
            return {"mean_surprise": 0.0, "surprise_variance": 0.0}
        return {
            "mean_surprise": float(np.mean(self.surprise_history)),
            "surprise_variance": float(np.var(self.surprise_history)),
            "recent_surprise_rate": float(
                np.mean([abs(s) > 0.5 for s in self.surprise_history[-20:]])
            ),
        }


class SurpriseMeter:
    """
    Multi-metric surprise meter supporting several detection methods.

    Supports chi2, latent_kl, manifold_dist, reconstruction, and predictive modes.

    Usage (as expected by tests)::

        meter = SurpriseMeter(mode=SurpriseType.CHI2)
        surprise = meter.compute_surprise(innov=innov_vec, S=cov_matrix)

        meter2 = SurpriseMeter(mode=SurpriseType.RECONSTRUCTION)
        surprise = meter2.compute_surprise(x=original, x_recon=reconstructed)
    """

    def __init__(
        self,
        metrics: list[str] | None = None,
        mode: "SurpriseType | str" = SurpriseType.RECONSTRUCTION,
        baseline_window: int = 50,
        window_size: int = 20,
        adaptive_threshold: bool = True,
    ):
        """
        Initialize surprise meter.

        Args:
            metrics: List of SurpriseType values to track.
            mode: Primary surprise metric (SurpriseType enum or string value).
            baseline_window: Rolling window size for baseline statistics.
            window_size: Window for rolling statistics output.
            adaptive_threshold: Whether to use adaptive thresholds.
        """
        # Normalise mode to SurpriseType enum
        if isinstance(mode, str):
            mode = SurpriseType(mode)
        self.mode: SurpriseType = mode
        self.baseline_window = baseline_window
        self.window_size = window_size
        self.adaptive_threshold = adaptive_threshold

        self.metrics = metrics or [m.value for m in SurpriseType]
        self.surprise_history: list[float] = []
        self.baseline_history: list[float] = []

        # Recent errors kept to exactly baseline_window entries (for tests)
        self.recent_errors: list[float] = []
        self.baseline_stats: dict = {"mean": 0.0, "std": 0.0, "n": 0}

        logger.info("Initialized SurpriseMeter with mode: %s", self.mode)

    # ------------------------------------------------------------------
    # Public interface expected by tests
    # ------------------------------------------------------------------

    def compute_surprise(
        self,
        innov: np.ndarray | None = None,
        S: np.ndarray | None = None,
        x: object | None = None,
        x_recon: object | None = None,
        observation: np.ndarray | None = None,
        prediction: np.ndarray | None = None,
        **kwargs: object,
    ) -> float:
        """
        Compute surprise for the current mode.

        Keyword args dispatched by mode:
        - CHI2: ``innov`` (innovation vector) + ``S`` (covariance matrix)
        - RECONSTRUCTION: ``x`` + ``x_recon`` (tensors or arrays)
        - LATENT_KL: ``q_mu`` + ``q_logvar``
        - MANIFOLD_DIST: ``q_mu``
        - PREDICTIVE: ``observation`` + ``prediction``

        Returns:
            Surprise value (float ≥ 0).
        """
        mode = self.mode
        if mode == SurpriseType.CHI2:
            surprise = self._chi2_surprise(innov, S)
        elif mode == SurpriseType.RECONSTRUCTION:
            surprise = self._reconstruction_error_tensors(x, x_recon)
        elif mode == SurpriseType.LATENT_KL or mode == SurpriseType.KL_DIVERGENCE:
            q_mu = kwargs.get("q_mu")
            q_logvar = kwargs.get("q_logvar")
            surprise = self._kl_divergence(q_mu, q_logvar)  # type: ignore[arg-type]
        elif mode == SurpriseType.MANIFOLD_DIST:
            q_mu = kwargs.get("q_mu")
            surprise = self._manifold_distance(q_mu)  # type: ignore[arg-type]
        elif mode == SurpriseType.PREDICTIVE:
            surprise = self._predictive_surprise(observation, prediction)
        else:
            surprise = 0.0

        self.surprise_history.append(surprise)
        self.update_baseline(surprise)
        return surprise

    def compute_normalized_surprise(
        self,
        innov: np.ndarray | None = None,
        S: np.ndarray | None = None,
        **kwargs: object,
    ) -> float:
        """
        Compute surprise normalised by running baseline statistics.

        Args:
            innov: Innovation vector (for CHI2 mode).
            S: Covariance matrix (for CHI2 mode).
            **kwargs: Forwarded to compute_surprise.

        Returns:
            Normalised surprise value (float ≥ 0).
        """
        raw = self.compute_surprise(innov=innov, S=S, **kwargs)
        baseline_std = self.baseline_stats.get("std", 0.0)
        if baseline_std > 1e-8:
            return float(abs(raw - self.baseline_stats["mean"]) / baseline_std)
        return float(abs(raw))

    def update_baseline(self, error: float) -> None:
        """
        Update rolling baseline statistics with a new error value.

        Args:
            error: New error / surprise value to incorporate.
        """
        self.baseline_history.append(error)
        # Keep only the most recent baseline_window entries
        if len(self.baseline_history) > self.baseline_window:
            self.baseline_history.pop(0)

        # recent_errors mirrors the bounded baseline history
        self.recent_errors = list(self.baseline_history)

        # Recompute stats
        arr = np.array(self.recent_errors)
        self.baseline_stats = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "n": len(arr),
        }

    # ------------------------------------------------------------------
    # Per-metric helpers
    # ------------------------------------------------------------------

    def _chi2_surprise(
        self,
        innovation: np.ndarray | None,
        covariance: np.ndarray | None = None,
    ) -> float:
        """Compute chi-squared surprise from innovation."""
        try:
            if innovation is None:
                return 0.0
            innov = np.asarray(innovation, dtype=float)
            if covariance is not None:
                cov = np.asarray(covariance, dtype=float)
                cov_inv = np.linalg.inv(cov + 1e-6 * np.eye(len(cov)))
                return float(innov @ cov_inv @ innov)
            return float(np.sum(innov**2))
        except Exception as exc:
            logger.warning("Chi2 computation failed: %s", exc)
            return 0.0

    def _reconstruction_error_tensors(
        self,
        x: object | None,
        x_recon: object | None,
    ) -> float:
        """Compute reconstruction error for tensor or array inputs."""
        try:
            if x is None or x_recon is None:
                return 0.0
            import torch

            if isinstance(x, torch.Tensor):
                x = x.detach().float()
            if isinstance(x_recon, torch.Tensor):
                x_recon = x_recon.detach().float()
            x_arr = np.asarray(x, dtype=float).flatten()
            xr_arr = np.asarray(x_recon, dtype=float).flatten()
            return float(np.linalg.norm(x_arr - xr_arr))
        except Exception as exc:
            logger.warning("Reconstruction error computation failed: %s", exc)
            return 0.0

    def _kl_divergence(
        self,
        q_mu: np.ndarray | None,
        q_logvar: np.ndarray | None,
    ) -> float:
        """Compute KL divergence of latent posterior from prior."""
        try:
            if q_mu is None or q_logvar is None:
                return 0.0
            return float(-0.5 * np.sum(1 + q_logvar - q_mu**2 - np.exp(q_logvar)))
        except Exception as exc:
            logger.warning("KL divergence computation failed: %s", exc)
            return 0.0

    def _manifold_distance(self, q_mu: np.ndarray | None) -> float:
        """Compute manifold distance (Euclidean norm of latent mean)."""
        try:
            if q_mu is None:
                return 0.0
            return float(np.linalg.norm(q_mu))
        except Exception as exc:
            logger.warning("Manifold distance computation failed: %s", exc)
            return 0.0

    def _reconstruction_error(
        self,
        x_recon: np.ndarray | None,
        observation: np.ndarray | None,
    ) -> float:
        """Compute reconstruction error for numpy arrays."""
        try:
            if x_recon is None or observation is None:
                return 0.0
            return float(np.linalg.norm(np.asarray(observation) - np.asarray(x_recon)))
        except Exception as exc:
            logger.warning("Reconstruction error computation failed: %s", exc)
            return 0.0

    def _predictive_surprise(
        self,
        observation: np.ndarray | None,
        prediction: np.ndarray | None,
    ) -> float:
        """Compute predictive surprise."""
        if observation is None or prediction is None:
            return 0.0
        return float(np.linalg.norm(np.asarray(observation) - np.asarray(prediction)))

    # ------------------------------------------------------------------
    # Batch compute (legacy interface)
    # ------------------------------------------------------------------

    def compute(
        self,
        observation: np.ndarray | None = None,
        prediction: np.ndarray | None = None,
        innov: np.ndarray | None = None,
        q_mu: np.ndarray | None = None,
        q_logvar: np.ndarray | None = None,
        x_recon: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Compute surprise signals for all configured metrics (batch interface).

        Returns:
            Dict of metric name → surprise value.
        """
        results: dict[str, float] = {}
        for metric in self.metrics:
            if metric in (SurpriseType.CHI2.value, "chi2"):
                results["chi2"] = self._chi2_surprise(innov)
            elif metric in (SurpriseType.LATENT_KL.value, "latent_kl"):
                results["latent_kl"] = self._kl_divergence(q_mu, q_logvar)
            elif metric in (SurpriseType.MANIFOLD_DIST.value, "manifold_dist"):
                results["manifold_dist"] = self._manifold_distance(q_mu)
            elif metric in (SurpriseType.RECONSTRUCTION.value, "reconstruction"):
                results["reconstruction"] = self._reconstruction_error(
                    x_recon, observation
                )
            elif metric in (SurpriseType.PREDICTIVE.value, "predictive"):
                results["predictive"] = self._predictive_surprise(
                    observation, prediction
                )
        mode_key = self.mode.value if isinstance(self.mode, SurpriseType) else self.mode
        primary = results.get(mode_key, 0.0)
        self.surprise_history.append(primary)
        return results

    def get_statistics(self) -> dict:
        """Get rolling statistics from surprise history."""
        if not self.surprise_history:
            return {"mean": 0.0, "std": 0.0}
        window = self.surprise_history[-self.window_size :]
        return {
            "mean": float(np.mean(window)),
            "std": float(np.std(window)),
            "max": float(np.max(window)),
            "n_samples": len(self.surprise_history),
        }

    def reset(self) -> None:
        """Reset surprise meter state."""
        self.surprise_history.clear()
        self.baseline_history.clear()
        self.recent_errors.clear()
        self.baseline_stats = {"mean": 0.0, "std": 0.0, "n": 0}
        logger.debug("Reset surprise meter state")


class AdaptiveSurpriseDetector:
    """
    Adaptive multi-mode surprise detector.

    Reconstructed from src/models/__pycache__/surprise.cpython-313.pyc.
    Wraps SurpriseMeter with dynamic mode switching and failure handling.
    """

    def __init__(self, config: dict, baseline_window: int = 50):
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

    def compute(
        self, observation: np.ndarray, prediction: np.ndarray, **kwargs
    ) -> dict[str, float]:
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

    def get_statistics(self) -> dict:
        """Get current surprise statistics."""
        return self.meter.get_statistics()

    def reset(self) -> None:
        """Reset detector state."""
        self.meter.reset()
