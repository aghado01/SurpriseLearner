"""src-new — clean reimplementation of the Surprise Learner model.

See README.md for the formal specification.
"""

from .models import (
    ContextBelief,
    TrialOnsetSignal,
    PerceptualAccumulator,
    TrialResult,
    LikelihoodFn,
    RecursiveBayesianLearner,
    TrialRecord,
    make_learner,
)

__all__ = [
    "ContextBelief",
    "TrialOnsetSignal",
    "PerceptualAccumulator",
    "TrialResult",
    "LikelihoodFn",
    "RecursiveBayesianLearner",
    "TrialRecord",
    "make_learner",
]
