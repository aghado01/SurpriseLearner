"""
RecursiveBayesianLearner — coordinates the two-layer coupled belief system.

Implements the bidirectional interface described in the README:

  Context → Percept  :  TrialOnsetSignal(starting_point=B_0(d), threshold=θ(t))
  Percept → Context  :  (choice, RT, final_posterior) → KL surprise → B(y(t)) update

Neither layer has direct access to the other's internal state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .context import ContextBelief, TrialOnsetSignal
from .perceptual import LikelihoodFn, PerceptualAccumulator, TrialResult, _flat_likelihood


@dataclass
class TrialRecord:
    """Full record of a single trial for analysis."""

    trial: int
    onset: TrialOnsetSignal
    result: TrialResult
    outcome: str           # 'L' or 'R' — feedback from environment
    kl_surprise: float
    tonic_ne_before: float
    tonic_ne_after: float
    context_belief_before: np.ndarray
    context_belief_after: np.ndarray


class RecursiveBayesianLearner:
    """
    Two-layer hierarchical Bayesian model of adaptive perceptual decision-making.

    Couples a slow context belief B(y(t)) with a fast perceptual accumulator
    through the TrialOnsetSignal interface.  The context belief's mean biases
    the accumulator's starting point; its entropy (TonicNE) modulates the
    decision threshold.  The resulting explore/exploit behavior is emergent —
    no explicit policy is imposed.

    Parameters
    ----------
    context_belief : ContextBelief
        Maintains B(y(t)) over H context states.
    accumulator : PerceptualAccumulator
        Runs within-trial Bayesian accumulation with stopping rule.
    outcome_likelihood_fn : callable(outcome: str, context_index: int) -> float
        Computes P(R_t | y_t = i) for each context i.
        outcome is 'L' or 'R'; context_index ∈ {0, ..., H-1}.
        Defaults to a uniform placeholder — replace with a learned model.
    """

    def __init__(
        self,
        context_belief: ContextBelief,
        accumulator: PerceptualAccumulator,
        outcome_likelihood_fn: Any | None = None,
    ) -> None:
        self.context = context_belief
        self.accumulator = accumulator
        self._outcome_likelihood_fn = outcome_likelihood_fn or _uniform_outcome_likelihood

        self.trial_records: list[TrialRecord] = []
        self._trial_count = 0

    # ------------------------------------------------------------------
    # Main trial interface
    # ------------------------------------------------------------------

    def run_trial(
        self,
        observations: list[Any],
        outcome: str,
    ) -> TrialRecord:
        """Run one trial end-to-end.

        Parameters
        ----------
        observations : list
            Within-trial observations x_t(1), x_t(2), ...  Passed to the
            accumulator's likelihood function.  Can be images, scalars, etc.
        outcome : str
            'L' or 'R' — trial feedback R_t from the environment.

        Returns
        -------
        TrialRecord with full trial diagnostics.
        """
        self._trial_count += 1

        # Snapshot context state before update
        tonic_ne_before = self.context.tonic_ne()
        belief_before = self.context.belief.copy()

        # 1. Context layer → perceptual layer: onset signal
        onset = self.context.trial_onset_signal()

        # 2. Perceptual accumulation with threshold stopping rule
        result = self.accumulator.run_trial(onset, observations)

        # 3. Phasic surprise: KL(final_posterior ‖ B_0)  [Eq. 7]
        kl = PerceptualAccumulator.kl_divergence(
            result.final_posterior, onset.starting_point
        )

        # 4. Outcome likelihood vector P(R_t | y_t = i) for each context i
        outcome_ll = np.array([
            self._outcome_likelihood_fn(outcome, i)
            for i in range(self.context.n_contexts)
        ])

        # 5. Context layer update: gated by KL surprise  [Eq. 1]
        self.context.update(outcome_ll, kl_surprise=kl)

        record = TrialRecord(
            trial=self._trial_count,
            onset=onset,
            result=result,
            outcome=outcome,
            kl_surprise=kl,
            tonic_ne_before=tonic_ne_before,
            tonic_ne_after=self.context.tonic_ne(),
            context_belief_before=belief_before,
            context_belief_after=self.context.belief.copy(),
        )
        self.trial_records.append(record)
        return record

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def accuracy(self, last_n: int = 50) -> float:
        """Proportion of correct choices over the last N trials."""
        records = self.trial_records[-last_n:]
        if not records:
            return float('nan')
        return float(np.mean([r.result.choice == r.outcome for r in records]))

    def mean_rt(self, last_n: int = 50) -> float:
        """Mean reaction time (steps) over the last N trials."""
        records = self.trial_records[-last_n:]
        if not records:
            return float('nan')
        return float(np.mean([r.result.rt for r in records]))

    def mean_kl_surprise(self, last_n: int = 50) -> float:
        """Mean phasic KL surprise over the last N trials."""
        records = self.trial_records[-last_n:]
        if not records:
            return float('nan')
        return float(np.mean([r.kl_surprise for r in records]))

    def summary(self, last_n: int = 50) -> dict:
        return {
            'trial': self._trial_count,
            'accuracy': self.accuracy(last_n),
            'mean_rt': self.mean_rt(last_n),
            'mean_kl_surprise': self.mean_kl_surprise(last_n),
            'tonic_ne': self.context.tonic_ne(),
            'context_belief': self.context.belief.tolist(),
        }

    def reset(self) -> None:
        self.context.reset()
        self.trial_records.clear()
        self._trial_count = 0


# ------------------------------------------------------------------
# Default placeholders — replace with learned models
# ------------------------------------------------------------------

def _uniform_outcome_likelihood(outcome: str, context_index: int) -> float:
    """Placeholder: P(R_t | y_t) = 1 for all contexts.

    TODO: replace with learned context-conditional outcome model.
    Under uniform likelihood the context update is driven entirely by
    the KL surprise gate — context belief drifts only via the HMM prediction,
    not from feedback content.
    """
    return 1.0


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def make_learner(
    n_contexts: int = 2,
    tau: float = 0.99,
    p_direction_given_context: np.ndarray | None = None,
    delta_theta: float = 0.4,
    likelihood_fn: LikelihoodFn = _flat_likelihood,
    max_steps: int = 100,
) -> RecursiveBayesianLearner:
    """Construct a RecursiveBayesianLearner with sensible defaults.

    Parameters
    ----------
    n_contexts : int
        H — number of hidden context states.
    tau : float
        Self-transition probability.  Off-diagonal entries share (1-tau)/(H-1).
    p_direction_given_context : np.ndarray, shape (H, 2), optional
        P(d | y).  Defaults to a 2-context model:
          context 0 (left-biased):  P(L)=0.8, P(R)=0.2
          context 1 (right-biased): P(L)=0.2, P(R)=0.8
    delta_theta : float
        Maximum threshold width under full context confidence.
    likelihood_fn : LikelihoodFn
        log P(x | d=i) for the perceptual accumulator.
    max_steps : int
        Hard cap on within-trial accumulation steps.
    """
    # Build near-identity HMM transition matrix
    off = (1.0 - tau) / max(n_contexts - 1, 1)
    T = np.full((n_contexts, n_contexts), off)
    np.fill_diagonal(T, tau)

    if p_direction_given_context is None:
        if n_contexts == 2:
            p_direction_given_context = np.array([
                [0.8, 0.2],   # context 0: left-biased
                [0.2, 0.8],   # context 1: right-biased
            ])
        else:
            # Uniform default for other H
            p_direction_given_context = np.full((n_contexts, 2), 0.5)

    ctx = ContextBelief(
        n_contexts=n_contexts,
        transition_matrix=T,
        p_direction_given_context=p_direction_given_context,
        delta_theta=delta_theta,
    )
    acc = PerceptualAccumulator(likelihood_fn=likelihood_fn, max_steps=max_steps)
    return RecursiveBayesianLearner(context_belief=ctx, accumulator=acc)
