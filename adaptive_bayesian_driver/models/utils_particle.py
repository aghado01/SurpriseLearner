"""
Particle filter utilities for adaptive Bayesian learning.

Reconstructed from PYC bytecode analysis (src/models/__pycache__/utils_particle.cpython-313.pyc).
Classes recovered: AdaptiveParticleFilter, ContextAwareParticleFilter, BayesianParticleFilter.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class AdaptiveParticleFilter:
    """
    Particle filter with adaptive noise and resampling.

    Key Features:
    - Adaptive process noise based on particle spread
    - Adaptive resampling threshold
    - Systematic resampling algorithm
    """

    def __init__(self, config: Dict):
        """
        Initialize adaptive particle filter.

        Args:
            config: Configuration with keys:
                n_particles, state_dim, observation_dim,
                process_noise_std, observation_noise_std,
                adaptive_noise, resample_threshold, adaptive_resampling.
        """
        self.n_particles = config.get('n_particles', 100)
        self.state_dim = config.get('state_dim', 4)
        self.observation_dim = config.get('observation_dim', 2)
        self.process_noise_std = config.get('process_noise_std', 0.1)
        self.observation_noise_std = config.get('observation_noise_std', 0.5)
        self.adaptive_noise = config.get('adaptive_noise', True)
        self.resample_threshold = config.get('resample_threshold', 0.5)
        self.adaptive_resampling = config.get('adaptive_resampling', True)

        # Initialise particles and weights
        self.particles = np.random.randn(self.n_particles, self.state_dim)
        self.weights = np.ones(self.n_particles) / self.n_particles

        logger.info("Initialized AdaptiveParticleFilter with %d particles", self.n_particles)

    # ------------------------------------------------------------------
    # Core predict / update
    # ------------------------------------------------------------------

    def predict(
        self,
        control_input: Optional[np.ndarray] = None,
        transition_model: Optional[Callable] = None,
    ) -> None:
        """
        Prediction step: propagate particles through transition model.

        Args:
            control_input: Optional control signal.
            transition_model: Optional callable(particles, control) → particles.
        """
        if transition_model is not None:
            self.particles = transition_model(self.particles, control_input)
        else:
            noise_std = self._compute_adaptive_noise() if self.adaptive_noise else self.process_noise_std
            noise = np.random.randn(self.n_particles, self.state_dim) * noise_std
            self.particles = self.particles + noise

    def update(
        self,
        observation: np.ndarray,
        observation_model: Optional[Callable] = None,
        likelihood_function: Optional[Callable] = None,
    ) -> None:
        """
        Update step: reweight particles from observation likelihood.

        Args:
            observation: Current observation vector.
            observation_model: Optional callable(particles) → predicted observations.
            likelihood_function: Optional callable(observation, predicted) → likelihoods.
        """
        if likelihood_function is not None:
            likelihoods = likelihood_function(observation, self.particles)
        else:
            likelihoods = self._default_gaussian_likelihoods(observation, observation_model)

        self.weights *= likelihoods
        weight_sum = self.weights.sum()
        if weight_sum > 0:
            self.weights /= weight_sum
        else:
            self.weights = np.ones(self.n_particles) / self.n_particles

        # Resample if effective sample size is low
        threshold = self._compute_adaptive_threshold() if self.adaptive_resampling else self.resample_threshold
        eff_n = 1.0 / (self.weights ** 2).sum()
        if eff_n < threshold * self.n_particles:
            self._resample()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _default_gaussian_likelihoods(
        self,
        observation: np.ndarray,
        observation_model: Optional[Callable],
    ) -> np.ndarray:
        """Compute default Gaussian likelihoods."""
        if observation_model is not None:
            predicted = observation_model(self.particles)
        else:
            predicted = self.particles[:, :len(observation)]

        diff = observation - predicted
        log_likelihoods = -0.5 * np.sum((diff / self.observation_noise_std) ** 2, axis=-1)
        return np.exp(log_likelihoods - log_likelihoods.max())

    def _compute_adaptive_noise(self) -> float:
        """Compute adaptive process noise based on particle spread."""
        spread = np.std(self.particles, axis=0).mean()
        return max(self.process_noise_std * 0.1, min(spread * 0.1, self.process_noise_std))

    def _compute_adaptive_threshold(self) -> float:
        """Compute adaptive resampling threshold."""
        return self.resample_threshold

    def _resample(self) -> None:
        """Resample particles using systematic resampling."""
        indices = self._systematic_resample()
        self.particles = self.particles[indices]
        self.weights = np.ones(self.n_particles) / self.n_particles

    def _systematic_resample(self) -> np.ndarray:
        """Systematic resampling algorithm."""
        positions = (np.arange(self.n_particles) + np.random.uniform()) / self.n_particles
        cumsum = np.cumsum(self.weights)
        indices = np.searchsorted(cumsum, positions)
        return np.clip(indices, 0, self.n_particles - 1)

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------

    def get_state_estimate(self) -> np.ndarray:
        """Get current state estimate (weighted mean)."""
        return np.average(self.particles, weights=self.weights, axis=0)

    def get_state_uncertainty(self) -> np.ndarray:
        """Get current state uncertainty (weighted covariance diagonal)."""
        mean = self.get_state_estimate()
        diff = self.particles - mean
        return np.average(diff ** 2, weights=self.weights, axis=0)

    def get_weighted_covariance(self) -> np.ndarray:
        """Compute weighted covariance matrix."""
        mean = self.get_state_estimate()
        diff = self.particles - mean
        return (self.weights[:, None] * diff).T @ diff

    def reset(self) -> None:
        """Reset the particle filter."""
        self.particles = np.random.randn(self.n_particles, self.state_dim)
        self.weights = np.ones(self.n_particles) / self.n_particles
        logger.debug("Reset AdaptiveParticleFilter")


class ContextAwareParticleFilter(AdaptiveParticleFilter):
    """
    Particle filter with explicit context / regime tracking.

    Maintains a distribution over context labels alongside the state,
    enabling soft switching between behavioural modes.
    """

    def __init__(self, config: Dict):
        """
        Initialize context-aware particle filter.

        Args:
            config: Extends AdaptiveParticleFilter config with:
                n_contexts, context_transition_prob, context_noise_std.
        """
        super().__init__(config)
        self.n_contexts = config.get('n_contexts', 3)
        self.context_transition_prob = config.get('context_transition_prob', 0.05)
        self.context_noise_std = config.get('context_noise_std', 0.1)

        # Context beliefs: (n_particles,) integer labels
        self.context_labels = np.zeros(self.n_particles, dtype=int)
        self.context_probs = np.ones((self.n_particles, self.n_contexts)) / self.n_contexts

        logger.info(
            "Initialized ContextAwareParticleFilter with %d contexts", self.n_contexts
        )

    def predict(
        self,
        control_input: Optional[np.ndarray] = None,
        transition_model: Optional[Callable] = None,
    ) -> None:
        """Prediction step with context awareness."""
        super().predict(control_input, transition_model)
        self._predict_context_evolution()

    def _predict_context_evolution(self) -> None:
        """Predict context evolution."""
        switch_mask = np.random.random(self.n_particles) < self.context_transition_prob
        new_contexts = np.random.randint(0, self.n_contexts, self.n_particles)
        self.context_labels = np.where(switch_mask, new_contexts, self.context_labels)

    def update_context(
        self,
        observation: np.ndarray,
        context_likelihood: Optional[Callable] = None,
    ) -> None:
        """Update context beliefs."""
        if context_likelihood is not None:
            likelihoods = context_likelihood(observation, self.context_labels)
            self.weights *= likelihoods
            weight_sum = self.weights.sum()
            if weight_sum > 0:
                self.weights /= weight_sum
            else:
                self.weights = np.ones(self.n_particles) / self.n_particles

    def get_context_estimate(self) -> Dict:
        """Get current context estimate."""
        context_probs = np.bincount(self.context_labels, weights=self.weights, minlength=self.n_contexts)
        return {
            'most_likely_context': int(np.argmax(context_probs)),
            'context_probabilities': context_probs.tolist(),
        }


class BayesianParticleFilter(AdaptiveParticleFilter):
    """
    Particle filter with Bayesian uncertainty propagation.

    Integrates a Gaussian prior over state with the particle-based
    posterior, providing principled uncertainty quantification.
    """

    def __init__(self, config: Dict):
        """
        Initialize Bayesian particle filter.

        Args:
            config: Extends AdaptiveParticleFilter config with:
                prior_precision, likelihood_precision.
        """
        super().__init__(config)
        self.prior_precision = config.get('prior_precision', 1.0)
        self.likelihood_precision = config.get('likelihood_precision', 1.0)

        # Prior parameters
        self.prior_mean = np.zeros(self.state_dim)
        self.prior_cov = np.eye(self.state_dim) / self.prior_precision

        logger.info("Initialized BayesianParticleFilter")

    def bayesian_update(
        self,
        observation: np.ndarray,
        observation_model: Optional[Callable] = None,
    ) -> Dict:
        """Bayesian update with uncertainty propagation."""
        self.update(observation, observation_model)

        # Update Gaussian posterior approximation
        posterior_mean = self.get_state_estimate()
        posterior_cov = self.get_weighted_covariance()

        # Combine prior and particle posterior
        prior_precision_mat = np.linalg.inv(self.prior_cov)
        posterior_precision = prior_precision_mat + self.likelihood_precision * np.eye(self.state_dim)
        posterior_cov_combined = np.linalg.inv(posterior_precision)

        return {
            'posterior_mean': posterior_mean,
            'posterior_cov': posterior_cov,
            'combined_posterior_cov': posterior_cov_combined,
        }

    def get_bayesian_estimate(self) -> Dict:
        """Get Bayesian state estimate with uncertainty."""
        return {
            'mean': self.get_state_estimate(),
            'uncertainty': self.get_state_uncertainty(),
            'covariance': self.get_weighted_covariance(),
        }

