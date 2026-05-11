"""src_new — clean reimplementation of the Surprise Learner model.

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
    ExpansiveReLUGenerator,
    DirectionalGenerator,
    make_generator,
    flat_direction_likelihood,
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
    "ExpansiveReLUGenerator",
    "DirectionalGenerator",
    "make_generator",
    "flat_direction_likelihood",
]
