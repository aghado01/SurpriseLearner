## Standard Adaptive Bayesian (e.g. Behrens et al. 2007, Nassar et al. 2010)

The canonical formulation maintains a belief over a scalar environmental statistic — typically the probability of one outcome — and updates it trial by trial with a learning rate that itself adapts to estimated volatility. The most common form is a hierarchical model where:

- Level 1 estimates the current outcome probability $\hat{\mu}(t)$
- Level 2 estimates environmental volatility $\hat{\sigma}(t)$
- High estimated volatility increases the learning rate at Level 1

The key difference from your model: **there is no perceptual layer**. The observation on each trial is a single binary outcome $R_t$, taken as ground truth. There is no within-trial evidence accumulation, no starting-point bias, no threshold. The model is purely a belief tracker over outcome statistics. The "surprise" signal (often called unsigned prediction error) drives volatility estimation, but it has no effect on how the agent _perceives_ the current trial's stimulus — only on how much it _learns_ from the outcome. The coupling is strictly bottom-up: percept → update. There is no top-down arm.

Behrens-style models also typically assume a single context dimension (e.g. probability of reward on left vs. right) rather than a discrete context identity. Your model maintains a belief over _which regime_ is active from a finite set — a categorically different inference problem.

## Particle Filter (e.g. Doucet, or neuroscience applications like Daw \& Courville)

A particle filter approximates a posterior over a latent state using a population of weighted samples ("particles"), each representing a hypothesis about the current state. After each observation, particles are reweighted by their likelihood and resampled. This is a general-purpose inference engine, not a model of behavior.

The confusion here is that your `_ParticleBayesianLearner` in `src/` _uses_ a particle filter as the inference mechanism inside the context layer — but the particle filter is the **solver**, not the model. The model is the generative structure (two coupled HMMs, bidirectional interface). A particle filter could implement Level 1 inference without changing anything about what the model claims. Equivalently, the closed-form categorical update in your MATLAB (direct Bayes on a 7-state discrete distribution) is also just a solver — it's exact inference on a small discrete space, where particles aren't needed.

The failure mode in `src/` was treating the particle filter as the model itself, which led to building `RecursiveBayesianLearner` around particle mechanics rather than around the generative structure. The generative structure got replaced by heuristics.

## RL / Bayesian RL (e.g. Dayan \& Daw, Gershman \& Niv)

RL models maintain a value function $Q(s, a)$ — expected future reward for taking action $a$ in state $s$ — and update it via reward prediction errors $\delta = R_t - Q(s_t, a_t)$. Bayesian RL variants put a prior over $Q$ values or over the transition model, but the fundamental object is still a value function being shaped by reward.

The structural difference from your model is deep:

- RL separates _learning_ (updating Q) from _deciding_ (policy $\pi(a|s)$). Exploration is a separate policy layer — epsilon-greedy, softmax temperature, UCB bonus — imposed on top of the value function. It is not derived from the belief state.
- Your model has no value function and no policy. The "decision" is a belief threshold crossing. Exploration emerges because the same belief state that produces the decision _also_ sets the threshold for how much evidence is required. There is no explicit policy object anywhere.
- RL's prediction error $\delta$ is a scalar signed error on reward. Your phasic KL surprise (Eq. 7) is an information-theoretic divergence between two probability distributions. These are formally related (KL generalizes log-likelihood ratio) but the KL signal is richer — it carries information about _how surprised_ the perceptual posterior is relative to the prior, not just whether the outcome was better or worse than expected.

The most important distinction: in RL, the agent _chooses_ to explore. In your model, the agent _cannot help_ exploring when context is uncertain — the threshold collapse is not a decision, it is a mechanical consequence of the belief state. This is more consistent with the phenomenology of post-switch behavior in animals and humans, where the increase in response variability looks involuntary, not strategic.

## The Closest Prior Work

The model that comes closest to yours is **Yu \& Dayan (2005)** — which you already cited in the MATLAB as the inspiration for `TonicNE = 1 - max(B(y))`. Their model also identifies tonic NE with unexpected uncertainty (context-level surprise) and phasic NE with expected uncertainty (within-context prediction error), and connects both to cholinergic/noradrenergic neuromodulation. The difference is that Yu \& Dayan's model is a two-state (known/unknown context) belief tracker without a perceptual accumulation layer. Your model extends it by:

1. Generalizing the context space to $H$ discrete regimes (not just known/unknown)
2. Adding the full within-trial evidence accumulation layer (the drift-diffusion process with $K$ observations)
3. Making the coupling bidirectional — Yu \& Dayan compute the tonic signal but don't feed it back as a threshold parameter on perception
4. Deriving the starting-point bias from the context mean, which Yu \& Dayan don't model

The Mathys et al. (2011) **Hierarchical Gaussian Filter** (HGF) is another close relative — a hierarchical model with precision-weighted prediction errors that propagates uncertainty top-down. But HGF operates on continuous Gaussian beliefs at every level, uses precision (inverse variance) as the coupling weight, and has no discrete context identity or within-trial accumulator. Its "perception" is a point estimate updated by prediction error, not a sequential evidence race with a context-modulated threshold.
