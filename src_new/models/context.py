"""
Context belief — slow (tonic) timescale.

Maintains B(y(t)) = P(y_t | R_1, ..., R_t): a distribution over H discrete
context states.  Updated once per trial via HMM prediction + outcome likelihood.

Equations referenced from README:
  (1)  B(y(t)) ∝ P(R_t | y_t) · Σ_{y'} P(y_t | y') · B(y(t-1))
  (2)  TonicNE(t) = 1 - max_y B(y(t))
  (3)  B_0(d) = Σ_y P(d | y) · B(y(t-1))
  (6)  θ(t) = 0.5 - (1 - TonicNE(t-1)) · Δθ
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrialOnsetSignal:
    """Signal passed from context layer to perceptual layer at trial onset.

    starting_point: B_0(d), shape (2,), sums to 1.  [L, R] direction belief.
    threshold:      θ(t) ∈ (0, 0.5).  Accumulator stops when belief exits
                    [θ, 1-θ].  Wide when context is certain; narrow when uncertain.
    """

    starting_point: np.ndarray  # shape (2,)
    threshold: float             # scalar ∈ (0, 0.5)


class ContextBelief:
    """
    Bayesian belief over H discrete context states.

    Parameters
    ----------
    n_contexts : int
        H — number of hidden context states.
    transition_matrix : np.ndarray, shape (H, H)
        P(y_t | y_{t-1}).  Rows sum to 1.  Near-identity (high self-transition τ).
    p_direction_given_context : np.ndarray, shape (H, 2)
        P(d | y) for d ∈ {L, R}.  Used to compute trial-onset starting point B_0.
    delta_theta : float
        Δθ ∈ (0, 0.5) — maximum threshold width under full context confidence.
    initial_belief : np.ndarray or None, shape (H,)
        B(y(0)).  Defaults to uniform.
    """

    def __init__(
        self,
        n_contexts: int,
        transition_matrix: np.ndarray,
        p_direction_given_context: np.ndarray,
        delta_theta: float = 0.4,
        initial_belief: np.ndarray | None = None,
    ) -> None:
        assert transition_matrix.shape == (n_contexts, n_contexts)
        assert p_direction_given_context.shape == (n_contexts, 2)
        assert 0 < delta_theta < 0.5

        self.n_contexts = n_contexts
        self.transition_matrix = transition_matrix          # (H, H)
        self.p_dir_given_ctx = p_direction_given_context    # (H, 2)
        self.delta_theta = delta_theta

        if initial_belief is None:
            self.belief = np.ones(n_contexts) / n_contexts
        else:
            self.belief = np.asarray(initial_belief, dtype=float)
            self.belief /= self.belief.sum()

        # History
        self.belief_history: list[np.ndarray] = [self.belief.copy()]
        self.tonic_ne_history: list[float] = [self.tonic_ne()]

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def tonic_ne(self) -> float:
        """TonicNE(t) = 1 - max_y B(y(t)).  Eq. (2).

        0 when fully confident in one context; approaches 1 when maximally uncertain.
        """
        return float(1.0 - np.max(self.belief))

    def trial_onset_signal(self) -> TrialOnsetSignal:
        """Compute the TrialOnsetSignal for the next trial.

        starting_point = B_0(d) via Eq. (3): Σ_y P(d|y) · B(y(t-1))
        threshold      = θ(t)  via Eq. (6): 0.5 - (1 - TonicNE) · Δθ
        """
        # Eq. (3): B_0(d) shape (2,)
        b0 = self.p_dir_given_ctx.T @ self.belief   # (2, H) @ (H,) → (2,)
        b0 = np.clip(b0, 1e-8, 1 - 1e-8)
        b0 /= b0.sum()

        # Eq. (6)
        tne = self.tonic_ne()
        theta = 0.5 - (1.0 - tne) * self.delta_theta
        theta = float(np.clip(theta, 1e-4, 0.5 - 1e-4))

        return TrialOnsetSignal(starting_point=b0, threshold=theta)

    def update(self, outcome_likelihood: np.ndarray, kl_surprise: float) -> None:
        """Update B(y(t)) after observing trial outcome.  Eq. (1).

        Parameters
        ----------
        outcome_likelihood : np.ndarray, shape (H,)
            P(R_t | y_t = i) for each context i.  Caller computes this from
            the observed outcome and the context-conditional outcome model.
        kl_surprise : float
            KL(posterior || B_0) from the perceptual layer.  Gates update
            magnitude — high KL means clear perceptual evidence, so the outcome
            is more informative about context.
        """
        # HMM prediction: Σ_{y'} P(y_t | y') · B(y(t-1))
        predicted = self.transition_matrix.T @ self.belief   # (H,)

        # Likelihood weighting (gated by phasic KL surprise)
        kl_gate = float(np.clip(kl_surprise, 0.0, 1.0))
        weighted_likelihood = 1.0 + kl_gate * (outcome_likelihood - 1.0)

        updated = predicted * weighted_likelihood
        total = updated.sum()
        if total > 0:
            self.belief = updated / total
        else:
            self.belief = predicted / predicted.sum()

        self.belief_history.append(self.belief.copy())
        self.tonic_ne_history.append(self.tonic_ne())

    def reset(self) -> None:
        """Reset to uniform belief."""
        self.belief = np.ones(self.n_contexts) / self.n_contexts
        self.belief_history = [self.belief.copy()]
        self.tonic_ne_history = [self.tonic_ne()]
