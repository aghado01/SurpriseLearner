"""
HMM Volatility Controller for hierarchical volatility regime management.

Implements a Hidden Markov Model over volatility regimes, providing a
two-level hierarchy: HMM regime transitions control the parameters of
the lower-level context-bias drift process.

HMM volatility states → Context bias y(t) → Stimulus z(t) → Observations x(t,k)
"""

import logging
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


class VolatilityRegime(Enum):
    """Volatility regime labels for the HMM states."""

    STABLE = "stable"
    MODERATE = "moderate"
    VOLATILE = "volatile"


class HMMVolatilityController:
    """
    Hierarchical volatility controller using a Hidden Markov Model.

    Level 1: HMM transitions between volatility regimes (stable / moderate / volatile).
    Level 2: Drift-diffusion context-bias dynamics whose parameters are set by
             the current HMM regime.
    """

    STATE_NAMES = [
        VolatilityRegime.STABLE,
        VolatilityRegime.MODERATE,
        VolatilityRegime.VOLATILE,
    ]

    def __init__(self, config: dict | None = None):
        """
        Initialize HMM volatility controller.

        Args:
            config: Optional configuration dict with key ``n_hidden_states``.
        """
        self.config = config or {}
        n_hidden_states = self.config.get("n_hidden_states", 3)

        # HMM states represent different volatility regimes
        self.volatility_states = {
            "stable": {"hazard_rate": 0.001, "tau_drift": 50},
            "moderate": {"hazard_rate": 0.005, "tau_drift": 30},
            "volatile": {"hazard_rate": 0.02, "tau_drift": 10},
        }

        # HMM transition matrix between volatility regimes
        self.transition_matrix = self._init_transition_matrix(n_hidden_states)
        self.emission_params = self._init_emission_params(n_hidden_states)

        self.current_volatility_state = 0  # Start in 'stable'
        self.current_bias = 0.5
        self.target_bias = 0.5
        self.step_count = 0
        self.history: list[dict] = []

        logger.info(
            "Initialized HMMVolatilityController with %d hidden states",
            n_hidden_states,
        )

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_transition_matrix(self, n: int) -> np.ndarray:
        """Initialize HMM transition matrix."""
        if n == 3:
            return np.array(
                [
                    [0.95, 0.04, 0.01],  # stable   → {stable, moderate, volatile}
                    [0.05, 0.90, 0.05],  # moderate → …
                    [0.10, 0.20, 0.70],  # volatile → …
                ]
            )
        # Generic: high self-transition probability
        T = np.full((n, n), 0.05 / max(n - 1, 1))
        np.fill_diagonal(T, 0.95)
        T /= T.sum(axis=1, keepdims=True)
        return T

    def _init_emission_params(self, n: int) -> list[dict]:
        """Initialize emission parameters for each hidden state."""
        params = []
        for i in range(n):
            params.append(
                {
                    "mean": i / max(n - 1, 1),  # 0 = stable, 1 = volatile
                    "std": 0.1,
                }
            )
        return params

    # ------------------------------------------------------------------
    # Core update
    # ------------------------------------------------------------------

    def update(self, surprise_signal: float = 0.0) -> float:
        """
        Advance one timestep: update HMM state, then evolve context bias.

        Args:
            surprise_signal: Optional external signal that can nudge the
                             hidden state distribution.

        Returns:
            Current context bias (float in [0, 1]).
        """
        self._update_hidden_state(surprise_signal)
        self._evolve_bias()
        self.step_count += 1

        state_name = self.STATE_NAMES[self.current_volatility_state].value
        self.history.append(
            {
                "step": self.step_count,
                "volatility_state": state_name,
                "current_bias": self.current_bias,
                "target_bias": self.target_bias,
            }
        )
        return self.current_bias

    # Alias used by VolatilityController-style callers
    def update_step(self) -> float:
        """Alias for :meth:`update`."""
        return self.update()

    def _update_hidden_state(self, surprise_signal: float) -> None:
        """Update hidden state based on transition probabilities."""
        probs = self.transition_matrix[self.current_volatility_state]
        self.current_volatility_state = int(np.random.choice(len(probs), p=probs))

    def _evolve_bias(self) -> None:
        """Drift current bias toward target bias using regime parameters."""
        state_key = self.STATE_NAMES[self.current_volatility_state].value
        params = self.volatility_states[state_key]
        hazard_rate = params["hazard_rate"]
        tau_drift = params["tau_drift"]

        # Occasional target switches driven by hazard rate
        if np.random.random() < hazard_rate:
            self.target_bias = float(np.random.choice([0.2, 0.8]))
            logger.debug("Context switch: target_bias=%.2f", self.target_bias)

        # Smooth drift toward target
        alpha = 1.0 / tau_drift
        self.current_bias += alpha * (self.target_bias - self.current_bias)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_current_bias(self) -> float:
        """Get current directional bias."""
        return self.current_bias

    def get_current_regime(self) -> str:
        """Get current volatility regime label."""
        return self.STATE_NAMES[self.current_volatility_state].value

    def get_statistics(self) -> dict:
        """Get statistics about volatility behaviour."""
        if not self.history:
            return {}
        regimes = [h["volatility_state"] for h in self.history]
        biases = [h["current_bias"] for h in self.history]
        return {
            "mean_bias": float(np.mean(biases)),
            "bias_std": float(np.std(biases)),
            "regime_counts": {
                r.value: regimes.count(r.value) for r in VolatilityRegime
            },
            "total_steps": self.step_count,
        }

    def reset(self) -> None:
        """Reset controller state."""
        self.current_volatility_state = 0
        self.current_bias = 0.5
        self.target_bias = 0.5
        self.step_count = 0
        self.history.clear()
        logger.debug("Reset HMMVolatilityController")
