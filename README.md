# Surprise Learner: Coupled Phasic-Tonic Bayesian Model — Formal Specification

## Overview

The Surprise Learner is a hierarchical Bayesian model of adaptive perceptual decision-making under non-stationary task conditions. It couples two timescales of inference — within-trial perceptual accumulation (fast/phasic) and across-trial context belief updating (slow/tonic) — through a bidirectional interface in which the tonic context belief simultaneously biases the starting point and the decision threshold of the phasic accumulator. This coupling is not a design choice imposed on the model; it is a structural consequence of deriving both perceptual parameters from the same hierarchical belief state.

The model is explicitly **not** a standard adaptive Bayesian classifier, a particle filter with learned weights, or a reinforcement learning agent. It is a generative probabilistic model of how hierarchical uncertainty propagates across time in a dynamic environment, and how that uncertainty produces emergent exploration/exploitation behavior without any explicit policy over those states.

---

## Generative Structure

### The Environment

The environment has three levels of structure, operating at distinct timescales:

- **Slow (context):** A hidden context variable \(y(t) \in \{1, \ldots, H\}\) governs the probability distribution over outcomes. Context evolves across trials according to a near-identity transition matrix with self-transition probability \(\tau \approx 1\), making covert context switches rare but possible.

- **Medium (stimulus identity):** A stimulus \(z(t) \in \{1, \ldots, 7\}\) is drawn on each trial from the context-conditional distribution \(P(z_t \mid y_t)\). The stimulus determines the true direction \(d(t) \in \{L, R\}\) with probability \(P(d_t \mid z_t)\), and sets the perceptual difficulty \(\eta(z_t)\).

- **Fast (observations):** Within a trial, a sequence of noisy binary observations \(x_t(k) \in \{0, 1\}\) is emitted by a Bernoulli process parametrized by \(\eta(z_t)\):

\[P(x_t(k) \mid z_t) = \eta(z_t)^{x_t(k)} \cdot (1 - \eta(z_t))^{1 - x_t(k)}\]

where \(\eta\) indexes a psychometric function over stimulus discriminability. Values of \(\eta\) near 0.5 produce maximally ambiguous observations; values near 0 or 1 produce highly informative ones.

---

## The Observer's Inference Problem

The observer does not have access to \(y(t)\), \(z(t)\), or \(d(t)\). It must infer all three from the stream of within-trial observations \(x_t(k)\) and trial-outcome feedback \(R_t \in \{L, R\}\). The model maintains two explicit belief states, one at each timescale, and couples them at the trial boundary.

---

## Level 1 — Context Belief (Tonic Timescale)

The observer maintains a belief distribution over context \(B(y(t)) = P(y_t \mid R_1, \ldots, R_t)\). This is updated once per trial, after feedback is received, via Bayes' rule with HMM prediction:

\[B(y(t)) \propto P(R_t \mid y_t) \cdot \sum_{y'} P(y_t \mid y') \cdot B(y(t-1))\] \[(1)\]

where:

- \(P(R_t \mid y_t)\) is the likelihood of the observed outcome under each context — the context-conditional outcome probability, marginalized over stimulus identity
- \(\sum_{y'} P(y_t \mid y') \cdot B(y(t-1))\) is the one-step HMM prediction, which slightly diffuses the belief according to the transition matrix

The tonic NE signal is defined as:

\[\text{TonicNE}(t) = 1 - \max_y B(y(t))\] \[(2)\]

This is identically the complement of the MAP context probability — equivalently, a monotone function of the entropy of \(B(y(t))\). It is high when context is uncertain and low when the observer is confident about the current regime. This formulation follows Yu & Dayan (2005) in spirit but is derived from a full HMM posterior rather than a two-state model.

---

## Level 2 — Perceptual Decision-Making (Phasic Timescale)

### Trial-Onset Prior (Top-Down Directional Bias)

At the onset of each trial, before any within-trial observations are accumulated, the observer initializes its directional belief by marginalizing the context belief over stimulus-to-direction mappings:

\[B_0(d) = \sum_y P(d \mid y) \cdot B(y(t-1))\] \[(3)\]

This is the **starting point** of the within-trial evidence accumulator. It encodes the directional prediction of the current context belief — if the context strongly predicts rightward outcomes, \(B_0(d=R)\) will be substantially above 0.5. The accumulator therefore begins off-center, biased toward the contextually expected direction.

### Within-Trial Belief Accumulation

Given starting point \(B_0(d)\), the observer updates its directional belief sequentially over within-trial observations \(k = 1, 2, \ldots\) :

\[B(d \mid x_t(1:k)) \propto P(x_t(k) \mid d) \cdot B(d \mid x_t(1:k-1))\] \[(4)\]

where the likelihood \(P(x_t(k) \mid d)\) is computed by marginalizing over stimulus identity under the observer's current knowledge of \(P(z \mid d)\). This is a recursive Bayesian update — equivalent to a Bayesian drift-diffusion process in which each observation nudges the belief in proportion to its diagnosticity.

### Decision Threshold (Top-Down Tonic Modulation)

The accumulation terminates when the directional belief exits the interval \([\theta(t), 1 - \theta(t)]\):

\[\text{decide when} \quad B(d=L \mid x_t(1:k)) \notin (\theta(t),\ 1 - \theta(t))\] \[(5)\]

The threshold \(\theta(t)\) is modulated by the tonic NE signal at the start of trial \(t\):

\[\theta(t) = \frac{1}{2} - \left(1 - \text{TonicNE}(t-1)\right) \cdot \Delta\theta\] \[(6)\]

where \(\Delta\theta \in (0, 0.5)\) is a scaling parameter controlling the maximum threshold width. When \(\text{TonicNE}\) is low (confident context), \(\theta(t)\) is small — the bounds are wide, the accumulator must reach extreme probability before stopping, and the decision is well-informed. When \(\text{TonicNE}\) is high (uncertain context), \(\theta(t)\) approaches 0.5 — the bounds collapse, the accumulator stops early on weak evidence, and the decision is near-random.

This is the **threshold effect** of tonic NE: not a directional signal, but a non-directional temperature that modulates how much evidence the perceptual layer demands before committing.

### Decision and Reaction Time

The observer's choice is the direction with higher belief at stopping time \(K\):

\[\hat{d}(t) = \arg\max_d \; B(d \mid x_t(1:K))\]

The reaction time is \(\text{RT}(t) = K\), the number of within-trial observations accumulated before threshold crossing.

---

## The Bidirectional Coupling

The context belief \(B(y(t-1))\) exerts two distinct, separable influences on the perceptual layer at each trial onset:

| Effect | Mechanism | Axis | Driven by |
|---|---|---|---|
| Directional bias | Shifts starting point \(B_0(d)\) toward contextually expected direction | X-axis (starting position) | Mean of \(B(y)\) via \(P(d \mid y)\) |
| Evidence demand | Sets threshold width \(\theta(t)\); wide when confident, narrow when uncertain | Y-axis (decision boundary) | Entropy of \(B(y)\) via \(\text{TonicNE}\) |

Both effects derive from the same belief state. No separate signals are required. The mean of \(B(y)\) carries the directional prediction; the concentration (max probability, equivalently entropy) carries the confidence-as-temperature signal. These are orthogonal properties of the same distribution.

---

## Emergent Exploration / Exploitation

The model produces explore/exploit behavior as a **structural consequence** of the coupled beliefs, not as an explicit policy. No epsilon-greedy rule, UCB bonus, or softmax temperature parameter is imposed from outside.

### Exploitation Regime

When \(B(y)\) is concentrated on the correct context:

- \(\text{TonicNE}\) is low → threshold is wide → full evidence accumulation → high decision accuracy
- \(B_0(d)\) is biased toward the correct direction → accumulator starts with a head start → fast decisions (short RT)
- Feedback is consistent with context prediction → \(B(y)\) remains concentrated → regime is self-reinforcing

### Exploration Regime

After a covert context switch, outcomes begin contradicting the prior \(B_0(d)\):

- Surprising feedback updates \(B(y)\) away from the old context → entropy rises → \(\text{TonicNE}\) increases
- Rising \(\text{TonicNE}\) collapses \(\theta(t)\) → accumulator stops earlier → decisions made on less evidence → accuracy drops
- Near-random decisions sample a wider range of outcomes → some outcomes are consistent with the new context
- These outcomes gradually shift \(B(y)\) toward the new regime → entropy falls → \(\text{TonicNE}\) decreases → threshold widens again
- Exploitation in the new context resumes

This produces a characteristic **dip-and-recovery** accuracy curve following each covert context switch. The dip is fast (tonic uncertainty rises quickly from a burst of surprising outcomes) and the recovery is gradual (random sampling is an inefficient way to acquire the new context). The asymmetry between descent and recovery rate is a specific model prediction that is consistent with the empirical LC-NE literature.

### The Self-Regulating Property

The KL divergence between the final within-trial posterior and the trial-onset prior:

\[\text{Surprise}(t) = \text{KL}\!\left(B(d \mid x_t(1:K)) \;\|\; B_0(d)\right)\] \[(7)\]

is the phasic signal that drives the Eq. (1) context update. However, under high \(\text{TonicNE}\), the threshold collapse means the posterior \(B(d \mid x_t(1:K))\) does not travel far from \(B_0(d)\) — so the KL surprise is suppressed. This creates a natural damping: as tonic uncertainty rises, the phasic signal weakens, preventing runaway context belief erosion. The system has an equilibrium uncertainty level set by the environmental parameters \(\tau\) (context switch rate) and \(\eta\) (observation informativeness), not by any tuned hyperparameter.

---

## Key Distinctions from Related Models

| Property | Surprise Learner | Standard Hierarchical Bayes | RL / Bayesian RL |
|---|---|---|---|
| Explore/exploit mechanism | Emergent from belief entropy | Not addressed | Explicit policy (UCB, ε-greedy) |
| Tonic signal | Non-directional temperature on decision threshold | N/A | N/A |
| Phasic signal | KL divergence of within-trial posterior from prior | Prediction error (scalar) | Reward prediction error |
| Perceptual bias | Starting-point shift from context mean | Not modeled at perceptual level | Not modeled |
| Coupling direction | Bidirectional: context → percept, percept → context | Typically unidirectional (bottom-up) | N/A |
| Self-stabilization | KL suppression under high tonic NE | Not present | Not present |

---

## Interface Contract Between Layers

At each trial boundary, the context layer passes a `TrialOnsetSignal` to the perceptual layer:

- **`starting_point`** \(= B_0(d)\): a 2-vector summing to 1, derived from Eq. (3). Sets the initial position of the within-trial accumulator.
- **`threshold`** \(= \theta(t)\): a scalar in \((0, 0.5)\), derived from Eq. (6). Sets the decision boundary width.

At trial end, the perceptual layer returns to the context layer:

- **`choice`** \(= \hat{d}(t)\): the committed decision
- **`RT`** \(= K\): number of observations accumulated
- **`final_posterior`** \(= B(d \mid x_t(1:K))\): the terminal within-trial belief, used to compute phasic surprise via Eq. (7)

The phasic surprise from Eq. (7) gates the magnitude of the Eq. (1) context update. All coupling between timescales passes through this interface. Neither layer has direct access to the other's internal state.

---

## Parameters

| Parameter | Symbol | Role |
|---|---|---|
| Context self-transition probability | \(\tau\) | Controls how rarely the context switches; sets equilibrium exploration rate |
| Psychometric difficulty | \(\eta(z)\) | Per-stimulus observation informativeness |
| Fixed threshold (baseline) | \(\Delta\theta\) | Maximum threshold width under full confidence |
| Number of contexts | \(H\) | Dimensionality of context belief |
| Initial context belief | \(B(y(0))\) | Prior over contexts at trial 1 |

