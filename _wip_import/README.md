# WIP Migration Staging Area

This directory contains content recovered from the
`surprise-learning-exploration-exploitation-wip` repository that needs to be reviewed
and reconciled with the current SurpriseLearner structure.

## Source

Repository: `aghado01/surprise-learning-exploration-exploitation-wip`
Branches captured: `main` (SHA `f4d672d5`) and `hardening_phase_1` (SHA `e8412a1`)

## Contents

### `src/` — Original WIP Source Tree

The original pre-refactoring source code from the WIP project. Much of this content
has already been migrated into SurpriseLearner but under different paths:

| WIP path | Current SurpriseLearner equivalent | Status |
|---|---|---|
| `src/models/RecursiveBayesianLearner.py` | `adaptive_bayesian_driver/models/recursive_bayesian_learner.py` | **Review needed** — likely diverged |
| `src/models/SurpriseDetector.py` | `adaptive_bayesian_driver/models/surprise_detector.py` | Likely refactored |
| `src/models/PretrainedReLUGenerator.py` | `adaptive_bayesian_driver/models/pretrained_relu_generator.py` | Likely refactored |
| `src/models/AdaptiveDrivingSystem.py` | `.legacy/AdaptiveDrivingSystem.py` | Archived |
| `src/models/AutonomousLC_NE.py` | `.legacy/AutonomousLC_NE.py` | Archived |
| `src/models/AutonomousSurpriseDetection.py` | `.legacy/autonomous_surprise_detection.py` | Archived |
| `src/models/DigitalPerceptualDiscrimination.py` | `.legacy/DigitalPerceptualDiscrimination.py` | Archived |
| `src/models/TaskStructureDiscovery.py` | `.legacy/task_structure_discovery.py` | Archived |
| `src/models/emergent_bias_detection.py` | `.legacy/emergent_bias_detection.py` | Archived |
| `src/models/NaiveBayesianLearner` | (no equivalent found) | **Needs placement** |
| `src/environment/HMMVolatilityController.py` | `adaptive_bayesian_driver/environment/hmm_volatility_controller.py` | Likely refactored |
| `src/environment/ContinuousSceneGenerator.py` | `.legacy/ContinuousSceneGenerator.py` | Archived |
| `src/environment/DrivingSceneGenerator.py` | `.legacy/DrivingSceneGenerator.py` | Archived |
| `src/environment/NonStationaryEnvironment.py` | `.legacy/non_stationary_context_environment.py` | Archived |
| `src/environment/TimeVaryingBiasEnvironment.py` | `adaptive_bayesian_driver/environment/time_varying_bias_environment.py` | Likely refactored |
| `src/environment/TimeVaryingContextEnvironment.py` | `.legacy/time_varying_context_environment.py` | Archived |
| `src/environment/generator.py` | (check `adaptive_bayesian_driver/models/simple_relu_generator.py`) | **Review needed** |
| `src/environment/scene_generator.py` | `adaptive_bayesian_driver/environment/scene_renderer.py` | Likely refactored |
| `src/environment/surprise_detector.py` | `adaptive_bayesian_driver/models/surprise_detector.py` | Likely refactored |
| `src/environment/volatility_controller.py` | `adaptive_bayesian_driver/environment/volatility_controller.py` | Likely refactored |
| `src/environment/bias_context.py` | `.legacy/bias_context.py` | Archived |
| `src/tests/test_functionality.py` | (not found in SurpriseLearner) | **Needs placement** |
| `src/utils/get_feedback.py` | (not found in SurpriseLearner) | **Needs placement** |
| `src/utils/plot_analysis.py` | (not found in SurpriseLearner) | **Needs placement** |
| `src/utils/snippets.py` | `.legacy/snippets.py` | Archived |
| `src/utils/visualization.py` | `adaptive_bayesian_driver/utils/visualization.py` | Likely refactored |

### `scripts/` — Root-Level Test and Diagnostic Scripts

Scripts that lived at the root of the WIP project. Some may be superseded by content
in `.copilot/` or `tests/` in the current SurpriseLearner structure.

| Script | Purpose | Suggested placement |
|---|---|---|
| `ci_test.py` | CI validation runner | Review vs `.github/workflows/ci.yml` |
| `clean_whitespace.py` | Whitespace normalization | Review vs pre-commit hooks |
| `comprehensive_test.py` | Full test suite runner | Review vs `tests/` |
| `diagnostic.py` | Environment diagnostics | Review vs `.copilot/debugging/` |
| `final_validation.py` | Pre-commit validation | Review vs pre-commit config |
| `run_specific_tests.py` | Selective test runner | Review vs pytest markers |
| `test_debug.py` | Debug test harness | Review vs `.copilot/debugging/` |
| `test_particle_filter.py` | Particle filter tests | Review vs `tests/` |
| `test_scene_debug.py` | Scene renderer debug | Review vs `.copilot/debugging/` |
| `validate_build.py` | Build validation | Review vs CI workflow |

## Reconciliation Priority

1. **HIGH**: `src/models/RecursiveBayesianLearner.py` — diff against
   `adaptive_bayesian_driver/models/recursive_bayesian_learner.py` to ensure no
   implementation was lost during refactoring.

2. **MEDIUM**: `src/models/NaiveBayesianLearner`, `src/tests/test_functionality.py`,
   `src/utils/get_feedback.py`, `src/utils/plot_analysis.py` — no equivalent found;
   decide whether to place in `adaptive_bayesian_driver/` or `.legacy/`.

3. **LOW**: Scripts in `scripts/` — review for functionality not covered by existing
   tooling before archiving.
