"""
Perceptual accumulator — fast (phasic) timescale.

Runs the within-trial Bayesian belief accumulation and terminates when the
directional belief exits the threshold interval set by the context layer.

Equations referenced from README:
  (4)  B(d | x_t(1:k)) ∝ P(x_t(k) | d) · B(d | x_t(1:k-1))
  (5)  decide when B(d=L | x_t(1:k)) ∉ (θ(t), 1 - θ(t))
  (7)  Surprise(t) = KL(B(d | x_t(1:K)) ‖ B_0(d))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .context import TrialOnsetSignal


@dataclass(frozen=True)
class TrialResult:
    """Return value from a completed trial.

    choice         : 'L' or 'R' — committed decision.
    rt             : K — number of within-trial observations accumulated.
    final_posterior: B(d | x_t(1:K)), shape (2,).  Used to compute KL surprise.
    log_likelihoods: accumulated log-likelihoods per step (diagnostic).
    """

    choice: str                              # 'L' or 'R'
    rt: int                                  # steps until threshold crossing
    final_posterior: np.ndarray              # shape (2,)
    log_likelihoods: list[float] = field(default_factory=list)


# Likelihood function signature:
#   (observation: Any, direction_index: int) -> float
#   Returns log P(x | d=direction_index).  direction_index: 0=L, 1=R.
LikelihoodFn = Callable[[Any, int], float]


def _flat_likelihood(observation: Any, direction_index: int) -> float:
    """Placeholder: P(x|d) = 1 for both directions.

    With flat likelihood the posterior equals the prior — decisions are driven
    entirely by the context-derived starting point.  Replace with a
    direction-conditioned generative model once task acquisition is implemented.
    """
    return 0.0  # log 1 = 0


class PerceptualAccumulator:
    """
    Within-trial sequential Bayesian belief accumulator.

    Initialised each trial with a starting-point prior B_0(d) and a threshold
    θ(t) from the context layer.  Accumulates observations via Eq. (4) until
    the directional belief exits [θ, 1-θ] (Eq. 5).  Returns a TrialResult
    including the terminal posterior for KL surprise computation (Eq. 7).

    Parameters
    ----------
    likelihood_fn : LikelihoodFn, optional
        Computes log P(x | d=i) for each direction i ∈ {0, 1}.
        Defaults to flat (placeholder) — replace with generator-based likelihood.
    max_steps : int
        Hard cap on within-trial steps (prevents infinite loops with flat likelihood).
    """

    def __init__(
        self,
        likelihood_fn: LikelihoodFn = _flat_likelihood,
        max_steps: int = 100,
    ) -> None:
        self.likelihood_fn = likelihood_fn
        self.max_steps = max_steps

    def run_trial(
        self,
        onset: TrialOnsetSignal,
        observations: list[Any],
    ) -> TrialResult:
        """Accumulate observations until threshold crossing.

        Parameters
        ----------
        onset        : TrialOnsetSignal from ContextBelief.trial_onset_signal().
        observations : Sequence of within-trial observations x_t(1), x_t(2), ...
                       May be images, binary values, or any type accepted by
                       likelihood_fn.  The accumulator stops early if threshold
                       is crossed before the sequence is exhausted.

        Returns
        -------
        TrialResult with choice, RT, final_posterior, and log-likelihood trace.
        """
        belief = onset.starting_point.copy()   # B(d | x_t(0)) = B_0(d)
        theta = onset.threshold
        log_lls: list[float] = []

        for k, obs in enumerate(observations):
            if k >= self.max_steps:
                break

            # Eq. (4): Bayes update with log-space computation for stability
            log_ll = np.array([
                self.likelihood_fn(obs, 0),   # log P(x | d=L)
                self.likelihood_fn(obs, 1),   # log P(x | d=R)
            ])
            log_lls.append(float(np.max(log_ll)))

            log_belief = np.log(np.clip(belief, 1e-12, 1.0)) + log_ll
            log_belief -= np.max(log_belief)   # numerical stability
            belief = np.exp(log_belief)
            belief /= belief.sum()

            # Eq. (5): stopping rule
            if belief[0] <= theta or belief[0] >= (1.0 - theta):
                return TrialResult(
                    choice='L' if belief[0] > 0.5 else 'R',
                    rt=k + 1,
                    final_posterior=belief.copy(),
                    log_likelihoods=log_lls,
                )

        # Exhausted observations without threshold crossing — commit to MAP
        return TrialResult(
            choice='L' if belief[0] > 0.5 else 'R',
            rt=len(observations),
            final_posterior=belief.copy(),
            log_likelihoods=log_lls,
        )

    @staticmethod
    def kl_divergence(posterior: np.ndarray, prior: np.ndarray) -> float:
        """KL(posterior ‖ prior) — phasic surprise signal.  Eq. (7).

        Suppressed naturally when threshold collapse forces early stopping
        (posterior stays close to prior under high TonicNE).
        """
        p = np.clip(posterior, 1e-12, 1.0)
        q = np.clip(prior, 1e-12, 1.0)
        return float(np.sum(p * np.log(p / q)))
