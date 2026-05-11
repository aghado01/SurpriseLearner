Here is Claude's plan:

# Plan: Remove heuristics from RecursiveBayesianLearner — implement proper Bayesian structure

## Context

The `RecursiveBayesianLearner` class was damaged by a coding assistant that replaced every
probabilistic quantity in the user's three-level hierarchical Bayesian model with hard-coded
heuristics. The model (`y(t)` context → `z(t)` stimulus → `x_t(k)` observations → `R_t` feedback)
has a clear closed-form structure; the heuristics bypass it entirely.

The goal is to restore the three proper belief update equations and remove all heuristics.
The generator (task acquisition) is treated as a separate concern — left untouched.

---

## Scope

**One file changes:** `src/models/recursive_bayesian_learner.py`

Only the `RecursiveBayesianLearner` class is rewritten. The lower half of the file —
`InferenceMode`, `_BayesianLearnerBase`, `_GaussianBayesianLearner`, `_ParticleBayesianLearner`,
`recursive_bayesian_learner()` factory — is **untouched** (all tests depend on these).

No other files change. Config colors stay (SceneRenderer tests need them).

---

## What is removed

11 heuristic methods that replace the model's probabilistic quantities with shortcuts:

| Method                                  | Why it's wrong                                                       |
| --------------------------------------- | -------------------------------------------------------------------- |
| `_detect_danger_background()`           | Hard-codes `mean_intensity > 0.6` instead of learning `P(danger\|x)` |
| `_detect_left_orientation()`            | Gradient correlation heuristic instead of likelihood `P(x\|d=L)`     |
| `_apply_conservative_strategy()`        | "Prefer right turns" — arbitrary, not from model                     |
| `_apply_emergent_bias()`                | Ad-hoc action-error correlation instead of context belief            |
| `_assess_scene_difficulty()`            | Variance/edge heuristic instead of `η(z_t)` from model               |
| `_update_generator_weights()`           | Random noise perturbation — not a valid learning rule                |
| `_update_rule_knowledge()`              | Magic constant rule update — not from model                          |
| `_update_rule_confidence()`             | EMA with magic constants instead of context belief                   |
| `_update_conservative_bias()`           | Uncertainty heuristic not grounded in model                          |
| `_update_context_beliefs()`             | Error variance heuristic instead of `B(y(t))` update                 |
| `_update_beliefs_with_ego_experience()` | Weights 0.4/0.3/0.2/0.1 — not from model                             |

Also removed from `__init__`: `ego_vehicle_state` dict, `rule_violation_memory`,
`danger_avoidance_strength` — all domain-specific scaffolding that bypassed the math.

---

## What replaces them — the three belief update equations

### 1. Context belief: `B(y(t) | R_t, R_{t-1}...)`

Scalar `self.context_belief ∈ [0,1]` — probability the context is left-biased.

Updated at each step end with KL-gated feedback:

```python
def _update_context_belief(self, feedback: int, kl_gain: float) -> None:
    # Hazard drift toward uncertainty (context switching)
    self.context_belief = (1 - self.hazard_rate) * self.context_belief + self.hazard_rate * 0.5
    # KL-gated feedback integration: high KL (clear evidence) → stronger context update
    lr = 1.0 / self.tau_drift
    update = kl_gain * (feedback - 0.5)
    self.context_belief = float(np.clip(self.context_belief + lr * update, 0.0, 1.0))
```

### 2. Trial-onset prior: `B_0(d=L | R_{t-1}...)`

Marginalizes context belief over P(z=L | y=i) using the hazard rate as self-transition:

```python
def _compute_trial_prior(self) -> float:
    # B_0(d=L) = B(y=L)*P(z=L|y=L) + B(y=R)*P(z=L|y=R)
    tau = 1.0 - self.hazard_rate  # self-transition ≈ P(cue matches context)
    return float(np.clip(self.context_belief * tau + (1 - self.context_belief) * (1 - tau), 0.01, 0.99))
```

### 3. Perceptual update: `B(d | x_t(k)...)`

Bayes rule from generator reconstruction evidence:

```python
def _perceptual_update(self, prior: float, scene: torch.Tensor) -> float:
    """
    TODO: Replace with directional P(x|d=L) vs P(x|d=R) from task acquisition.
    With flat likelihood (generator not yet direction-conditioned), posterior = prior.
    Context belief drives decisions until directional likelihoods are available.
    """
    return prior
```

### KL divergence (gain multiplier)

```python
def _kl_binary(self, posterior: float, prior: float) -> float:
    """KL(B(d|obs) || B_0(d)) — gates how strongly R_t updates context belief."""
    p = np.clip(posterior, 1e-8, 1 - 1e-8)
    q = np.clip(prior, 1e-8, 1 - 1e-8)
    return float(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))
```

### Surprise signal (Bayes factor)

```python
def _compute_bayes_factor(self, posterior: float, prior: float) -> float:
    """B(d=L|obs) / B_0(d=L) — the NE/surprise analog from the model."""
    return posterior / (prior + 1e-8)
```

### Decision

```python
def _make_decision(self, belief: float, meta: dict) -> str:
    # TODO: replace with learned P(danger|x) from task acquisition
    danger_present = meta['danger_present']  # ground truth from environment for now
    left_cue_belief = belief > 0.5
    if danger_present:
        return 'right' if left_cue_belief else 'left'  # avoidance rule
    return 'left' if left_cue_belief else 'right'
```

---

## New `__init__` state

```python
# Belief state (the model)
self.context_belief: float = 0.5          # B(y(t)) — slow context
self.hazard_rate: float = config['volatility_parameters']['hazard_rate']
self.tau_drift: float = config['volatility_parameters']['tau_drift']

# History
self.evidence_history: list[float] = []   # reconstruction errors
self.context_history: list[float] = []    # B(y(t)) over time
self.performance_history: list[int] = []
self.bayes_factor_history: list[float] = []
```

---

## New `_process_single_scene()` flow

```
1. prior   = _compute_trial_prior()              # B_0 from context belief
2. belief  = _perceptual_update(prior, scene)    # B(d|x) — flat for now
3. action  = _make_decision(belief, meta)        # argmax, no heuristics
4. bf      = _compute_bayes_factor(belief, prior)  # surprise signal
5. feedback = 1 if action == meta['correct_action'] else 0
6. kl      = _kl_binary(belief, prior)           # gain multiplier
7. _update_context_belief(feedback, kl)          # B(y(t)) update
```

---

## get_learning_metrics() — reframed

Returns model-grounded quantities only (no ego-vehicle framing):

- `accuracy`: recent performance
- `context_belief`: current B(y(t))
- `mean_bayes_factor`: mean log surprise signal
- `mean_evidence`: mean reconstruction error

---

## Docstring / naming

All LC-NE, "ego vehicle", "noradrenergic", "tonic/phasic" terminology removed from
`RecursiveBayesianLearner` docstrings and comments. Variable names use model notation
where helpful (`prior`, `posterior`, `kl_gain`, `bayes_factor`).

---

## Tests

Existing tests in `tests/test_recursive_bayes.py` test only the lower-half components
(`_GaussianBayesianLearner` via `recursive_bayesian_learner()` factory, `SurpriseMeter`,
`AdaptiveParticleFilter`) — none of which change. All tests pass unchanged.

No new tests added in this pass; test coverage of `RecursiveBayesianLearner.process_scene_sequence()`
is a follow-on task.

---

## Verification

```
python -m pytest tests/ -v        # all existing tests pass
python -m ruff check src/         # no lint errors
python -c "
from src.models import RecursiveBayesianLearner
import yaml, torch
config = yaml.safe_load(open('config/experiment.yaml'))
learner = RecursiveBayesianLearner(config)
scenes = torch.randn(10, 64, 64)
meta = [{'correct_action': 'left', 'danger_present': False}] * 10
results = learner.process_scene_sequence(scenes, meta)
print(results['context_belief'][-1])   # should be a float
print(results['bayes_factor'][-1])
"
```
