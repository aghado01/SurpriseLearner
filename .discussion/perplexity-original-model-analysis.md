<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

# so i recovered my old work on the bayesian driver aka surprise learner project. it needs alot of work because i'm realizing that there are alot of bad things that got introduced by my much younger copilot a year ago. im trying to reorient the project and will largely be rewriting it from scratch but im trying to consolidate what ive got, what to keep, what the new roadmap is github `aghado01/project-snapshots/surprise-learner`. can you please do a thorough review

Now I have the complete picture — the source code from the snapshot, and the context from the prior Copilot/Claude session in the attached review doc. Let me write the full analysis.

This is a rich situation and I have everything I need. Here's the thorough review:

---

# Surprise Learner — Thorough Review

The codebase represents a **partially-recovered, partially-damaged** implementation of a 3-level hierarchical Bayesian adaptive learner. The theoretical core — your closed-form phasic-to-tonic coupling via KL-gated feedback — is sound and well-understood, but the current `src/` diverges from it in systematic ways introduced by the previous Copilot session. The previous Claude/Copilot review session (your `copilot-project-review.md`) already diagnosed the 11 heuristic methods and produced a clean rewrite plan that you approved, directing the work to `src_new/`. That plan is good — this review confirms it, sharpens the priorities, and extends the diagnosis to parts the prior session didn't cover.

---

## What You Actually Have

The snapshot at `aghado01/project-snapshots/surprise-learner` contains 23 Python files across `src/`:

| Module             | Files                                                                                                                                  | Status                                       |
| :----------------- | :------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------- |
| `src/environment/` | 6 files (ForkIntersectionGenerator, SceneRenderer, TaskHMM, VolatilityController, HMMVolatilityController, TimeVaryingBiasEnvironment) | Mostly salvageable                           |
| `src/models/`      | 8 files (base, RecursiveBayesianLearner, SurpriseDetector, utils_particle, Simple2LayerReLU, PretrainedReLUGenerator)                  | Mixed — core is broken, lower half is usable |
| `src/utils/`       | 4 files (device, compute_optimizations, demo, visualization)                                                                           | Partially usable, one is garbage             |
| `src/config.py`    | 1                                                                                                                                      | Keep                                         |

---

## What to Keep (High Confidence)

These components are either clean implementations or contain correctness that's worth preserving for `src_new/`:

**`_GaussianBayesianLearner` + `_ParticleBayesianLearner` + `recursive_bayesian_learner()` factory** — the lower half of `recursive_bayesian_learner.py`. The Gaussian learner correctly implements Kalman predict/update; the particle learner uses log-space weight updates (`log_w -= log_w.max()`, then `weights *= exp(log_w)`) and systematic resampling with ESS threshold. This is mathematically clean and directly corresponds to the `_ParticleBayesianLearner` as the inference engine for your `B(d | x_t(k))` perceptual layer. These are worth porting verbatim.

**`VariationalAutoencoder` in `base.py`** — has a correct `reparameterize()` method (`std = exp(0.5 * logvar); eps = randn_like(std); return mu + eps * std`) and a proper ELBO loss. The grep flagged it as missing reparametrization but a full read confirms it's there. The VAE's reconstruction error is your proxy for the Bayes factor computation and should be the backbone of the perceptual layer.

**`VolatilityController`** — the drift-diffusion process with `hazard_rate` and `tau_drift` is the right generative model for the environment's context dynamics. The parameters it exposes map directly to your context-belief update equation. Keep as-is.

**`ForkIntersectionGenerator`** — clean, self-contained scene synthesis with no hardcoded perception. Its `bias_history` output and the `current_bias` field are exactly what you need to evaluate the learner's context tracking. Keep.

**`AdaptiveParticleFilter.systematic_resample()`** and `BayesianParticleFilter.bayesian_update()` in `utils_particle.py` — correctly structured, though the `BayesianParticleFilter` combines a Gaussian prior with particle posterior in a somewhat ad hoc way (inverse-precision fusion). Useful as-is with caveats.

---

## What to Delete / Not Port

**`IntelComputeOptimizer` (`utils/compute_optimizations.py`)** — this is a textbook Copilot hallucination: an entire class hardcoded to a specific Intel 8-core / 32GB machine, scraping `platform.processor()` and setting `OMP_NUM_THREADS = 8` explicitly. It's brittle, non-portable, and has zero place in a research codebase. Delete. Replace with a two-liner `get_device()` in `utils/device.py` (which already exists and is fine).

**`RecursiveBayesianLearner` (the top class)** — the 11 heuristic methods identified in the prior session are confirmed: `_detect_danger_background()` hardcodes `mean_intensity > 0.6`, `_detect_left_orientation()` uses a pixel-gradient correlation trick, `_apply_conservative_strategy()` literally hardcodes "prefer right turns," and `_update_beliefs_with_ego_experience()` uses magic weights `[0.4, 0.3, 0.2, 0.1]`. None of this is your model. Delete the class body; the factory and learner bases below it are keepers.

**`PretrainedReLUGenerator` + `_pretrain_on_gratings()`** — explicitly bakes in the label structure before training, which is the opposite of the task-acquisition approach you want. The `simple_relu_generator.py` version's `optimize_latent()` is the correct instinct (gradient descent on reconstruction to infer latent) but the pretraining pipeline defeats it. Scrap pretraining; keep the generator architecture.

**`MNISTSceneRenderer`** — exists in `scene_renderer.py` alongside the real `SceneRenderer`. It's a side-loaded complexity with no clear role in the fork-intersection task. Probably a Copilot addition. Skip.

**The `RecursiveBayesianLearner`'s `ego_vehicle_state` dict, `rule_violation_memory`, `danger_avoidance_strength`** — as correctly identified in the prior session, these are domain scaffolding that hard-wire knowledge the model is supposed to discover.

---

## Bugs and Issues Not Previously Flagged

**Duplicate class definitions:** `VolatilityRegime` is defined in _both_ `volatility_controller.py` AND `hmm_volatility_controller.py`. `HMMVolatilityController` also appears in both files. This will cause import-order-dependent behavior. The `environment/__init__.py` imports from both, meaning whichever module loads last wins.

**`SurpriseDetector.compute_surprise()` isn't Bayesian** — despite `SurpriseType.KL_DIVERGENCE` existing as an enum value, the actual `compute_surprise()` method doesn't compute KL. It computes a normalized deviation from a running mean of reconstruction errors: `(current_error - mean_baseline) / mean_baseline`. That's a z-score proxy, not a Bayes factor. The `SurpriseType` enum is aspirational, not implemented. This is exactly where your KL-gated mechanism should live, but it doesn't yet.

**`TaskHMM` is not a full HMM** — it has `transition_matrix` and `emission_params` initialized, and an `alpha` variable (forward variable), but is missing the backward variable `beta`, the `gamma` (state occupation), and therefore cannot do Baum-Welch EM parameter estimation. What it does is forward filtering only, which is filtering not smoothing. If the intent was true online HMM learning, this is incomplete. If it was just filtering, rename it.

**`ParticleFilter` in `base.py`** — despite the grep initially flagging it, a closer read shows it _does_ normalize weights and _does_ implement systematic resampling. However it does so _before_ computing log-likelihoods (it multiplies raw weights by `exp(log_likelihoods)` rather than working fully in log-space), which can underflow for large particle counts. The `_ParticleBayesianLearner` version does this correctly; `base.py`'s `ParticleFilter` doesn't — it's the older, weaker version and should be retired in favor of the learner-based one.

**No random seed discipline** — there are 40+ `np.random` and `torch.rand` calls across the codebase with no consistent seed management. The `_BayesianLearnerBase` constructor has `if seed is not None: np.random.seed(seed)` but this only covers that class, and uses the deprecated global `np.random.seed()` rather than a `Generator` object. Reproducibility will be fragile.

---

## The Architecture You Actually Need (`src_new/` Roadmap)

Based on the prior session's diagnosis plus this review, here's what `src_new/` should contain and in what order to build it:

### Phase 1 — The Core Model Loop (Start Here)

The three-level model `y(t) → z(t) → x_t(k) → R_t` with your KL-gated update. This is `src_new/models/recursive_learner.py` per the agreed plan. The implementation outline from the prior session is correct — `_update_context_belief()`, `_compute_trial_prior()`, `_perceptual_update()` (stub), `_kl_binary()`, `_compute_bayes_factor()`, `_make_decision()`.[^1_1]

The key thing _not_ in that plan: `_perceptual_update()` is stubbed to `return prior` because the directional likelihoods `P(x|d=L)` vs `P(x|d=R)` aren't available yet. That's correct for now, but the VAE's reconstruction error needs to be wired _somewhere_ in Phase 1 even if it's just logging. It tells you how surprising the scene is, even if it can't yet tell you _in which direction_.

### Phase 2 — Generator + ELBO

Connect the `VariationalAutoencoder` (from `base.py`) as the perceptual likelihood model. The reconstruction error from the VAE is your empirical Bayes factor proxy — `E[log P(x|z)] ≈ -reconstruction_error`. The KL term in the ELBO is exactly the `_kl_binary()` quantity at the latent level. These should be computed together, not separately. This is the piece that was closest to correct in the original codebase but wired up wrong.

### Phase 3 — Directional Likelihoods (Task Acquisition)

This is the hard part and where the Voroninski/Helm.ai prior art comes in. `_perceptual_update()` gets a real implementation: the generator learns to assign differential reconstruction error to `d=L` vs `d=R` scenes without labeled supervision. Until you've worked through that corpus, stub this as a clearly-marked `TODO` with a clean interface contract rather than filling it in with heuristics.

### What Environment Files to Port

- Keep: `fork_intersection_generator.py`, `volatility_controller.py` (deduplicated), `time_varying_bias_environment.py`
- Assess: `task_hmm.py` — only port if you want the forward-filtering HMM; rename to `task_filter.py` if so
- Skip: `hmm_volatility_controller.py` (duplicate of volatility_controller), `scene_renderer.py` (MNISTSceneRenderer is dead weight)

### The Three-Timescale Environment (From Pseudocode)

The `NonStationaryEnvironment` pseudocode you identified — medium timescale (rule volatility, danger sign rules occasionally flip) and slow timescale (stimulus statistics drift) — aren't implemented yet. These are legitimate extensions for Phase 3+, but they're also a source of risk: without them, the task is simpler than your model assumes. The current `ForkIntersectionGenerator` only has fast timescale (bias drift). Don't add these until the core model loop is working.

---

## Summary Verdict

The biggest problem isn't bugs — it's that your theoretical model and the implementation are two separate things that don't talk to each other. The model (KL-gated context belief update, Bayes factor surprise signal, three-level hierarchy) is coherent and well-specified. The code (magic constants, gradient heuristics, z-score surprise) implements something else that happens to share variable names.[^1_1]

The prior session's rewrite plan for `RecursiveBayesianLearner` is the right starting move for `src_new/`, and the lower half of the file (the `_Gaussian` and `_Particle` learner bases) is genuinely clean work worth keeping. The environment is mostly sound. The utilities just need the Intel bloat removed. The VAE in `base.py` is correct and should be the backbone of Phase 2.

The one thing I'd push back on from the prior session: it scoped `_perceptual_update()` as purely a stub and moved on. That's fine for getting the model loop running, but you should be clear that a flat likelihood `P(x|d=L) = P(x|d=R) = 0.5` means context belief can only update from `R_t` feedback, not from visual evidence — so the learner will be essentially blind until Phase 3. That's an honest description of where the model is, and it's fine to build it that way intentionally, but it should be documented as a deliberate architectural placeholder rather than looking like the perceptual update is working.

What's the status of the `src_new/` directory — has any of the Phase 1 rewrite actually been committed yet, or is this review happening before any of that work started?

<div align="center">⁂</div>

[^1_1]: copilot-project-review.md

---

# i'm still in the planning phase, im still trying to understand how all the pieces that are sketched out so far even fit together. i also need to think through the progression of task complexity. I think the MNIST reference is there for a reason, I think i had been wanting to do an image classification simple version before moving to video frames e.g. do a very barebones vision task that implements the conceptual framework of making decisions based on visual evidence. later on i wanted to eventually build a full CARLA simulation with simulated camera data but that's not a priority. another thing i need to think about is creating a task that i can generate synthetic data for in order to do training. I also have to reevaluate what kinds of tools, models, frameworks i might have available to me today that weren't considered back then.

Good, I have current landscape context. Now let me think through the full architecture with you properly.

---

## Reorientation: Where This Project Lives Now

Before the roadmap, one important landscape note: the field has moved considerably since the original work. SPIKE (2025) at NeurIPS implements Bayesian surprise tracking in Video-LLMs using belief distributions over textual hypotheses, tracking KL between consecutive frame posteriors — [which is essentially an LLM-scale version of your core signal]. The `posteriors` PyTorch library (arxiv 2024) makes scalable Bayesian learning with proper posteriors accessible directly in PyTorch. These don't invalidate your project — they actually validate the theoretical direction — but they do change what tooling you should assume and what constitutes a novel contribution.[^2_1][^2_2]

---

## The Right Mental Model of the Task Stack

You're describing three nested levels of ambition. It's worth naming them explicitly so you can reason about what to build vs. what to defer:

| Level                 | Task                                                       | Generative data              | Decision                                    | Complexity          |
| :-------------------- | :--------------------------------------------------------- | :--------------------------- | :------------------------------------------ | :------------------ |
| **L1 — Core**         | Binary classification on static images                     | Synthetic (you own it fully) | Left vs. Right from visual evidence         | Implementable now   |
| **L2 — Sequential**   | Same, but observations arrive as a stream within a "trial" | Synthetic sequences          | Belief update over frames before committing | Requires working L1 |
| **L3 — Naturalistic** | CARLA / real camera video, scene understanding             | CARLA simulator              | Full driving decision                       | Long-term; not now  |

Your instinct about MNIST is exactly right — it belongs at **L1** as a task harness, not as a domain. MNIST digit pairs (e.g., 3 vs. 8, or 0 vs. 1 for a left-right analog) give you labeled, difficulty-controllable, variability-controllable data that you can generate infinite training runs from without any simulator. The `MNISTSceneRenderer` that Copilot introduced isn't wrong in spirit — it's wrong in execution because it bypassed the probabilistic structure.[^2_3]

---

## What L1 Actually Needs

The L1 task should be designed to _require_ the Bayesian structure to work well — otherwise you're just doing standard image classification with unnecessary machinery. The key ingredient: **a shifting prior with non-stationarity**.

A concrete L1 formulation that forces the model to use your framework:

- **Environment generates sequences** of images drawn from a binary class distribution where `P(class=A)` drifts according to your `VolatilityController` (hazard rate + drift — already implemented and clean )
- **Each "trial"** is a short burst of `k` noisy observations from the current class draw
- **The learner must** infer both the current class (fast, within-trial) and the current bias `P(class=A)` (slow, across trials)
- **Difficulty is controllable** by adding pixel noise, cropping, or blurring — your `η(z_t)` parameter maps to this directly
- **Feedback `R_t`** is the trial-end outcome — did you classify correctly?

This is minimal, fully synthetic, requires no simulator, and forces every component of your 3-level hierarchy to be load-bearing. If you use MNIST class pairs as the image source, you get human-interpretable difficulty variation for free.[^2_4]

---

## What Has Changed Since the Original Work

Things that weren't available or mature when this was originally conceived and are now directly relevant:

**`torchvision.datasets.MNIST` + DataLoader** — trivial to generate controlled batches, apply difficulty transforms, and build non-stationary sequences on the fly. No preprocessing pipeline needed.

**`torch.distributions`** — clean, differentiable implementations of Beta, Bernoulli, Gaussian, Dirichlet. Your `_kl_binary()` can be replaced by `torch.distributions.kl_divergence(Bernoulli(posterior), Bernoulli(prior))` with no numerical footguns.[^2_3]

**`posteriors` library** — if you want to go beyond your hand-rolled particle filter and Gaussian learner for the perceptual layer, this gives you SGMCMC-based Bayesian neural network inference that composes with PyTorch natively. Worth knowing exists; probably not needed for L1.[^2_2]

**`PyTorch-BayesianCNN`** — Bayes by Backprop with local reparameterization for CNNs. If the perceptual layer ever needs to be a proper Bayesian CNN rather than a fixed generative model, this is the reference implementation.[^2_4]

**`distrax` / `numpyro`** — if you ever want to move parts of the model to JAX for cleaner probabilistic programming, these are now mature. Not a reason to abandon PyTorch, but worth knowing.

---

## The Thing You Need to Resolve Before Writing Code

Your closed-form model has a clean architectural boundary: the **perceptual layer** (`P(x|z)`) and the **context layer** (`B(y(t))`). Right now the plan stubs out `_perceptual_update()` because directional likelihoods aren't available. But there are two very different ways to proceed:

**Option A — Fixed generative model, update only context**: The generator is pretrained (or initialized from MNIST statistics) and held fixed. The context layer does online learning. Cleaner theoretically, but the generator has to know something about the input domain to be useful — you can't escape some form of initialization.

**Option B — Joint online learning of both layers**: The generator and context update together. This is what task acquisition requires and what the Voroninski direction points to — but it's substantially harder to get stable.[^2_3]

The MNIST framing makes **Option A tractable** in a way the fork-intersection task didn't. A simple VAE trained on MNIST offline gives you `P(x|z)` that can distinguish digit classes with calibrated uncertainty. The online learning problem then cleanly isolates to the context layer — which is the part that contains your novel closed-form math. You can demonstrate the system working end-to-end at L1, then attack Option B as the L2/L3 advancement.

The risk of going straight to Option B at L1: you'll spend all your time stabilizing joint optimization and never demonstrate the core idea. The risk of Option A: it looks like you're punting on task acquisition (which you are, explicitly). The right move is probably **Option A with a clearly-documented interface boundary** — `_perceptual_update()` has a defined contract, is backed by an offline-trained VAE for now, and Option B is the stated Phase 2 target.

---

## Proposed Task Complexity Progression

```
Phase 0 — Synthetic only, no images
  └── BinaryContextLearner: VolatilityController generates P(A) drift,
      observations are noisy Bernoulli draws (no vision)
      Goal: Validate the 3-level math works, KL-gated update is correct

Phase 1 — MNIST classification as perceptual task
  └── MNISTContextLearner: VAE on MNIST digit pairs gives P(x|class),
      non-stationary class prior from VolatilityController,
      online context belief update via your closed-form
      Goal: First full visual demonstration

Phase 2 — Task acquisition (no pretraining)
  └── Same L1 environment but generator learns from scratch
      Voroninski/Helm.ai style optimization loop
      Goal: Remove pretrained VAE, directional likelihoods emerge

Phase 3 — Sequential observations within trial
  └── k frames per trial, within-trial belief update
      MNIST → fork-intersection synthetic → CARLA
```

Phase 0 is something you could build in a weekend and it would tell you whether the math is right before any vision is involved. That's the missing sanity check — right now the heuristics were papering over whether the core update equations actually converge.

---

## One Counter-Argument to Raise

The framing of "MNIST first, then video" is standard curriculum, but it has a trap: MNIST is so easy that a model with broken probabilistic structure will still perform adequately via pattern matching. Your 3-level hierarchy only _needs_ to work when the prior is shifting and the perceptual evidence is ambiguous. MNIST digit classification is rarely ambiguous enough to force the context layer to matter. You might need to **deliberately degrade the perceptual signal** (heavy noise, partial occlusion, or use genuinely confusable pairs like 3/8 or 6/9) to make the prior-driven inference load-bearing. Otherwise you'll validate a system that works for the wrong reasons.

What's your read on Phase 0 — do you have the derivation of the closed-form binary context update accessible enough to just implement it in isolation and test it on synthetic Bernoulli observations first?
<span style="display:none">[^2_10][^2_11][^2_12][^2_13][^2_14][^2_15][^2_16][^2_17][^2_18][^2_19][^2_20][^2_21][^2_22][^2_23][^2_24][^2_25][^2_26][^2_27][^2_28][^2_29][^2_30][^2_31][^2_5][^2_6][^2_7][^2_8][^2_9]</span>

<div align="center">⁂</div>

[^2_1]: https://arxiv.org/html/2509.23433v1

[^2_2]: https://arxiv.org/html/2406.00104v2

[^2_3]: copilot-project-review.md

[^2_4]: https://github.com/kumar-shridhar/PyTorch-BayesianCNN

[^2_5]: https://github.com/js05212/BayesianDeepLearning-Survey

[^2_6]: https://github.com/topics/pattern-recognition

[^2_7]: https://github.com/topics/regularization?l=python\&o=desc\&s=forks

[^2_8]: https://github.com/sandeep-sm

[^2_9]: https://github.com/cuixing158/Computer-Vision-in-DeepLearning

[^2_10]: https://github.com/fgregoretti/Cpp-AIF/blob/main/doc/active_inference.md

[^2_11]: https://github.com/SHI-Labs

[^2_12]: https://gist.github.com/Sohojoe/4068fe81ec3355a5f4190e10d8138cfc

[^2_13]: https://github.com/microsoft/bayesianize

[^2_14]: https://github.com/PetroIvaniuk/llms-tools?search=1

[^2_15]: https://github.com/tomekkorbak/active-inference

[^2_16]: https://github.com/mbiparva/ax-bo-image-classification

[^2_17]: https://github.com/Yanyi-Zhang/Awesome-Compositional-Zero-Shot

[^2_18]: https://github.com/pl-robotdecision/tutorials-active-inference

[^2_19]: https://www.biorxiv.org/content/10.64898/2026.02.26.708200v1.full

[^2_20]: https://openreview.net/forum?id=QLiXtWEAkq

[^2_21]: https://arxiv.org/pdf/2509.23433.pdf

[^2_22]: https://neurips.cc/virtual/2025/poster/116398

[^2_23]: https://arxiv.org/abs/2207.06415

[^2_24]: https://cvpr.thecvf.com/virtual/2025/poster/34196

[^2_25]: https://onlinelibrary.wiley.com/doi/full/10.1111/exsy.70106

[^2_26]: https://pmc.ncbi.nlm.nih.gov/articles/PMC8871280/

[^2_27]: https://www.sciencedirect.com/science/article/pii/S0010027725000046

[^2_28]: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2021.642780/full

[^2_29]: https://www.tandfonline.com/doi/full/10.1080/29979676.2025.2497555

[^2_30]: https://www.cs.ubc.ca/~vshwartz/publications.html

[^2_31]: https://en.wikipedia.org/wiki/Free_energy_principle

---

# well this is the model original

Good — this is the foundational diagram. Let me read it carefully.

This diagram is clean and unambiguous. Let me map out exactly what's here and what it implies for implementation.

## The Model, Precisely

The diagram specifies a **3-level hierarchical Bayes model** with a strict generative direction (top-down) and a strict inference direction (bottom-up via feedback). Here are the three update equations as written:

**1. Context update (slow — across trials):**

$$
B(y(t) \mid R_t, R_{t-1} \ldots) \propto P(R_t \mid y(t) = i) \cdot B(y_t = i \mid R_{t-1}, R_{t-2} \ldots)
$$

This is standard Bayes on the context variable. The prior is the previous context belief, the likelihood is how probable the feedback `R_t` was given context `i`. Context transitions at rate $\tau$ (self-transition probability) across trials — this is the HMM transition.

**2. Trial-onset prior for stimulus direction (marginalizing out context):**

$$
B_0(d_{z(t)} = i \mid R_{t-1}, R_{t-2} \ldots) \propto \sum_j L(d = i \mid y_{t-1} = j) \cdot B(y_{t-1} = j \mid R_{t-1}, R_{t-2} \ldots)
$$

This is a **predictive prior** — before seeing any observations on trial `t`, you marginalize your current context belief over the context-to-stimulus mapping `L(d=i | y=j)`. This is the thing that was most completely missing from `src/` — the `_compute_trial_prior()` in the Copilot plan approximates it, but the sum over `j` (context states) was collapsed to a scalar. With a binary context (`y ∈ {L-biased, R-biased}`) and binary direction (`d ∈ {L, R}`), `L(d=i | y=j)` is a 2×2 matrix — essentially the emission matrix of the context HMM.

**3. Within-trial perceptual update (fast — over observations within trial):**

$$
B(d_{z(t)}(k) \mid x_t(k), x_t(k-1) \ldots) \propto P(x_t(k) \mid d_t(k) = i) \cdot B(d_t(k) = i \mid x_t(k-1), x_t(k-2) \ldots, R_{t-1}, R_{t-2} \ldots)
$$

This is **recursive** — each new observation `x_t(k)` multiplies in via the likelihood `P(x_t(k) | d=i)`. The prior for the first observation `k=1` comes from Equation 2. This is where the VAE / generative model lives — it supplies `P(x | d=i)`.

---

## What This Clarifies About the Architecture

A few things that weren't obvious from the code alone become precise now:

**The context `y(t)` is the HMM state, and `τ` is the self-transition probability.** The `VolatilityController`'s `hazard_rate` is `1 - τ`. These are the same thing described from opposite directions. The `HMMVolatilityController` class in `src/` is therefore actually the right abstraction for the context layer — not the simpler `VolatilityController`. The duplication problem is that both coexist.

**Equation 2 is where `η(z_t)` enters.** The diagram shows `η(z_t)` as a modulation on the `P(z_t | y_t) → x_t(k)` pathway — cue difficulty scales how much each observation moves the belief. This is _not_ a separate module; it's a parameter of the likelihood `P(x | d=i)`. Higher `η` (harder) means `P(x | d=L)` and `P(x | d=R)` overlap more — flatter likelihoods, slower within-trial belief updates. The prior then dominates, which is exactly what you want: when the visual evidence is ambiguous, fall back on context.

**Feedback `R_t` connects to both Equation 1 and Equation 3.** In the diagram `R_t` feeds back to the context update (Eq. 1) directly, and also has an arrow back to the observation level — this is the KL-gated mechanism you described. The information extracted by Eq. 3 (how much the within-trial evidence moved belief) is the gain on the context update. Your derivation of this as reconstruction error ≈ KL is the ELBO connection — this is the crucial coupling.

---

## What the Three Equations Require from the Code

| Equation                  | Requires  | Status in `src/`                                 |
| :------------------------ | :-------- | :----------------------------------------------- | ---------------------------------------------------------------- |
| Eq. 1 — Context update    | `P(R_t    | y(t)=i)` — feedback likelihood per context state | **Missing** — no proper feedback likelihood model                |
| Eq. 2 — Trial-onset prior | `L(d=i    | y=j)` — emission matrix, + context belief        | **Partial** — `_compute_trial_prior()` in plan collapses the sum |
| Eq. 3 — Perceptual update | `P(x_t(k) | d=i)` — directional likelihood from generator    | **Stubbed** — VAE exists but not conditioned on direction        |

The emission matrix `L(d=i | y=j)` is the one thing not mentioned anywhere in the codebase. For a binary context / binary direction system it's a 2×2 matrix:

$$
L = \begin{pmatrix} P(d=L \mid y=L) & P(d=L \mid y=R) \\ P(d=R \mid y=L) & P(d=R \mid y=R) \end{pmatrix}
$$

For your fork-intersection task this is parameterized directly by `current_bias` from the `VolatilityController`. But it needs to be made explicit as a learnable or estimated quantity — the codebase never tracks it formally.

---

## The MNIST Framing Is Even Cleaner Than I Said

Looking at the diagram directly: for MNIST, `d ∈ {digit class A, digit class B}` (e.g. 3 vs. 8), `x_t(k)` is a noisy or partially-observed image, `y(t)` is the current class-distribution bias (which class is showing up more often), and `η(z_t)` is the digit confusability (controlled by noise level or pair choice). All three equations translate directly with zero modification. Equation 3 becomes standard Bayesian image classification using the VAE's `P(x | class)`. This is exactly what `MNISTSceneRenderer` was _trying_ to be — it just bypassed the equations.

---

## Concrete Implication for Phase 0

With this diagram, Phase 0 (synthetic binary, no images) maps to Equations 1 and 2 only — no generative model needed. Set `P(x_t(k) | d=i) = Bernoulli(0.9)` for correct direction and `Bernoulli(0.1)` for wrong direction (hard-coded, not learned). This lets you test whether the context belief tracking converges correctly before involving any neural network at all. You can validate `B(y(t))` tracks the true `current_bias` from the `VolatilityController` across context switches. That's the correctness test for the math that was never run.

Do you have a numeric form for `P(R_t | y(t) = i)` — the feedback likelihood in Equation 1 — from your original derivation? That's the one quantity whose closed form isn't obvious directly from this diagram.
<span style="display:none">[^3_1]</span>

<div align="center">⁂</div>

[^3_1]: image.jpg

---

# so there were two HMM processes, one was at the perceptual decision-making layer, which emitted sensory observations for the cue on a specific trial, and the other was the HMM controlling the task context probabilities about how often one or the other outcome would happen on average across some period of time. the link between phasic and tonic timescales was in measuring the surprise of a trial outcome against the marginalized prior

This is the key clarification. Let me make sure I have it exactly right.

## Two HMMs, Not One

You're describing a **coupled two-HMM architecture**:

**HMM-1 (Fast — Perceptual layer):** Operates _within_ a trial over `k` timesteps. Hidden state is `d_z(t)` — the direction/class of the stimulus on this trial. Emits observations `x_t(k)` with difficulty `η`. This is Equation 3 — the within-trial recursive update. The "phasic" signal lives here: each observation either confirms or surprises relative to the running belief about `d`.

**HMM-2 (Slow — Context layer):** Operates _across_ trials with self-transition `τ`. Hidden state is `y(t)` — the contextual regime (which direction is currently more probable). Emits the _stimulus identity_ `z(t)` via `P(z_t | y_t)`, not observations directly. This is Equations 1 and 2. The "tonic" signal lives here: the long-run background probability of being in each context state.

These were being **conflated** in `src/` — `HMMVolatilityController` and `TaskHMM` were both attempting to cover both layers without a clean boundary.

---

## The Phasic-Tonic Link — Precisely

The coupling you're describing is:

> **Surprise of trial outcome against the marginalized prior**

At the end of trial `t`, you have:

- The **marginalized prior** from Eq. 2: `B_0(d = i | R_{t-1}...)` — what you expected `d` to be, given only your context history, _before_ seeing any `x_t(k)`
- The **within-trial posterior** from Eq. 3: `B(d_{z(t)}(k_final) | x_t(1...k))` — what you inferred `d` to be after seeing all observations
- The **outcome** `R_t` — which was right

The phasic signal is the **Bayes factor** or equivalently the **KL divergence** between the within-trial posterior and the trial-onset prior:

$$
\text{Surprise}_t = \text{KL}\!\left(B(d \mid x_t(1{:}k)) \;\|\; B_0(d)\right)
$$

This measures: _how much did the visual evidence move my belief beyond what context alone would have predicted?_ High surprise = the percept was informative beyond the prior. Low surprise = the percept was consistent with what context predicted.

This surprise then **gates the tonic update** — it's the gain multiplier on Eq. 1. A trial where the percept was highly informative (high KL) should drive a stronger context belief update than a trial where the images were too noisy to tell anything. In closed form for binary distributions:

$$
\text{KL}(p \| q) = p \log\frac{p}{q} + (1-p)\log\frac{1-p}{1-q}
$$

where `p` = end-of-trial perceptual posterior for `d=L`, `q` = trial-onset prior `B_0(d=L)`. This is exactly what the `_kl_binary()` stub was meant to be — but now its _role_ in the architecture is precise: it's the phasic signal that modulates the tonic (Eq. 1) update.

---

## What This Means for the Feedback Likelihood

This also clarifies `P(R_t | y(t) = i)` from Equation 1 — the piece I asked about. It's **not** directly a function of the visual percept. It's computed by marginalizing over stimulus direction:

$$
P(R_t \mid y(t) = i) = \sum_j P(R_t \mid d = j) \cdot L(d = j \mid y = i)
$$

Where:

- `P(R_t | d=j)` is the **decision accuracy** — how likely is the correct outcome given the true direction? This depends on the learner's current decision rule and perceptual quality
- `L(d=j | y=i)` is the emission matrix from HMM-2

This means the feedback likelihood in the tonic update is actually **mediated** by the perceptual layer's performance — the tonic HMM learns from outcomes _weighted by how reliably those outcomes reflect the context_. That's the closed-form coupling. If the perceptual layer is noisy (low `P(R_t | d=j)`), context learning is damped. If it's sharp, context learning is fast.

---

## The Full Dataflow, Cleanly

```
Trial t begins
│
├─ HMM-2 transitions: y(t-1) →[τ]→ y(t)          [context HMM step]
├─ Eq. 2: Marginalize B(y(t)) → B_0(d)             [trial-onset prior]
├─ HMM-1 draws: y(t) → z(t) → x_t(1..k)           [stimulus + observations]
│
│  For k = 1..K:
│    Eq. 3: B(d|x_t(1:k)) ∝ P(x_t(k)|d) · B(d|x_t(1:k-1))   [perceptual update]
│
├─ Decision: argmax B(d | x_t(1:K))
├─ R_t observed
│
├─ PHASIC: KL(B(d|x_t(1:K)) ‖ B_0(d))             [surprise signal]
├─ Eq. 1: B(y(t)) ∝ P(R_t|y=i) · B(y(t-1))        [tonic context update]
│         gated by phasic KL gain
│
Trial t+1 begins
```

---

## What This Means for `src_new/`

The module boundary is now precise:

| Class               | Owns                                                    | HMM                          |
| :------------------ | :------------------------------------------------------ | :--------------------------- | --- | ----- |
| `ContextLearner`    | `B(y(t))`, Eq. 1 update, `τ`, emission matrix `L`       | HMM-2                        |
| `PerceptualLearner` | `B(d                                                    | x_t(k))`, Eq. 3 update, `P(x | d)` | HMM-1 |
| `SurpriseCoupling`  | `KL(posterior ‖ B_0)`, gates tonic update               | Link                         |
| `EnvironmentDriver` | Generates `y(t)`, draws `z(t)`, emits `x_t(k)` with `η` | Ground truth                 |

`EnvironmentDriver` is the only thing that needs `VolatilityController`. `ContextLearner` _infers_ what `EnvironmentDriver` is doing. The fact that the code was mixing these — using `VolatilityController` inside the learner — was the structural confusion that made everything a heuristic.

The `_GaussianBayesianLearner` and `_ParticleBayesianLearner` from `src/` both belong inside `PerceptualLearner` — they're the inference engines for HMM-1. `ContextLearner` is simpler: it's a scalar (binary case) or Dirichlet (multi-context case) belief updated by Eq. 1.

---

# it was also the case that the prior impacted the perceptual decision making dynamics e.g. it biased visual perception. this back and fourth between beliefs at the outset of the trial and how surprising the outcome was given that was the crux of the coupled model

Yes — and this is what makes the model genuinely interesting rather than just a standard hierarchical Bayes classifier.

## The Bidirectional Coupling

The flow isn't just bottom-up (percept → surprise → context update). The context prior **descends** and literally shapes what the perceptual layer sees as surprising. It's a closed loop:

```
B(y(t)) ──[Eq. 2]──→ B_0(d)  ──────────────────────────────┐
                               ↓ biases perceptual prior      │
                        B(d | x_t(1:k))  ←── P(x|d) · prior  │
                               ↓                              │
                        KL(posterior ‖ B_0(d))               │
                               ↓ phasic surprise signal       │
B(y(t+1)) ←──[Eq. 1, gated]─────────────────────────────────┘
```

The loop has a specific character: **the stronger your prior `B_0(d)`, the harder it is to generate a large KL surprise**. A confident context belief makes the trial-onset prior `B_0` sharp, which means even moderately informative observations produce low surprise — the percept was "expected." Only a genuinely contradictory outcome (the less probable direction occurring) generates a large KL, which then _does_ drive a strong context update. This is the self-regulating property: confident contexts are hard to dislodge, uncertain contexts are easy to update. That's not a design choice you made — it falls out of the KL geometry automatically.

## What "Biased Visual Perception" Means Formally

In Equation 3, the prior on the _first_ observation `k=1` is `B_0(d)` from Equation 2 — not a flat uniform prior. So the perceptual accumulation literally starts from a biased position:

$$
B(d \mid x_t(1)) \propto P(x_t(1) \mid d=i) \cdot B_0(d=i)
$$

A strong context prior (say `B_0(d=L) = 0.9`) means even a moderately R-consistent image gets interpreted as L, because the likelihood ratio `P(x|L)/P(x|R)` has to overcome a 9:1 prior odds. With `K` noisy observations, the question becomes how many contradictory frames it takes to flip the perceptual decision against a strong prior. This is directly analogous to the psychophysical phenomenon — prior expectations make ambiguous stimuli harder to perceive "correctly."

The tonic state (context confidence) therefore has two distinct effects:

| Tonic state           | Effect on perception                               | Effect on context learning                                |
| :-------------------- | :------------------------------------------------- | :-------------------------------------------------------- |
| Strong, correct prior | Perceptual decisions fast, few observations needed | Low KL surprise on expected trials, slow tonic update     |
| Strong, _wrong_ prior | Perceptual decisions resist contradictory evidence | High KL surprise when outcome is wrong, fast tonic update |
| Weak/uncertain prior  | Perceptual decisions slow, evidence-driven         | Moderate KL on most trials, steady tonic update           |

The "wrong prior" row is the most important — it's the mechanism by which the system _detects its own miscalibration_ and corrects. A run of high-surprise trials signals that the context model is wrong, not that the percepts are noisy. That's the phasic burst that drives a tonic shift.

## Why the Copilot Code Broke This

The heuristic methods in `RecursiveBayesianLearner` effectively **cut this loop**. By hardcoding `_detect_danger_background()` and `_apply_conservative_strategy()`, the perceptual layer no longer received a prior from the context — it had its own fixed rules. And without a prior-dependent perceptual posterior, the KL surprise signal was meaningless (or was replaced by the z-score proxy). The two HMMs became independent, and the entire point of the model — that tonic state _modulates_ perceptual sensitivity, and perceptual surprise _drives_ tonic shifts — was gone.

## Implication for `SurpriseCoupling`

The `SurpriseCoupling` module I named in the last response needs to do more than compute a KL at trial end. It needs to:

1. **At trial onset** — push `B_0(d)` down into `PerceptualLearner` as the initial prior for Eq. 3. This is the top-down bias.
2. **Within trial** — `PerceptualLearner` accumulates `B(d | x_t(1:k))` starting from that prior, not from uniform.
3. **At trial end** — compute `KL(B(d | x_t(1:K)) ‖ B_0(d))` and pass it as the gain to `ContextLearner`'s Eq. 1 update.

The module is essentially the **interface contract** between the two HMMs. It's small in code but carries all the conceptual weight of the model. In `src_new/` it probably lives as a dataclass or named tuple passed between `ContextLearner` and `PerceptualLearner` at each trial boundary — not a stateful class itself, but the structured message that couples the two.

This is also precisely why Phase 0 (no images, Bernoulli observations) is so valuable: you can test whether this coupling behaves correctly — whether the system self-corrects after context switches, whether confident priors slow perceptual updating appropriately — before any neural network is in the loop to obscure what's happening.

---

# yes and this is the basis of how homeostatic balance of exploration/exploitation happened as a consequence. having high uncertainty about what was coming during a given trial lead to noiser perceptual decisions, and the contextual uncertainty was driven up across several trials in recent history when the task probabilities changed and all of a sudden outcomes that defy expectations are being observed after a covert shift in the higher level HMM's probabilities

Yes — and this is the part that makes the model a genuine contribution rather than a repackaging of standard adaptive Bayes.

## The Emergent Explore/Exploit Balance

The key word is **emergent**. You didn't build an ε-greedy policy or a UCB bonus. The explore/exploit tradeoff falls out of the geometry of the two coupled beliefs:

**Exploitation regime** — context belief `B(y)` is confident, `B_0(d)` is sharp. Perceptual decisions are fast (prior-dominated, few observations needed to commit). KL surprise on expected trials is low. Tonic update is slow. The system is _locked in_ — efficiently exploiting the current context model.

**Exploration regime** — context belief `B(y)` is uncertain (entropy high), `B_0(d)` is flat. Perceptual decisions require more observations, are driven more by the evidence than the prior. Multiple trials produce high KL surprise because outcomes frequently contradict the weak prior. Tonic update is fast. The system is _actively revising_ — exploring to resolve context uncertainty.

The transition between these isn't triggered by a threshold or a timer. It's triggered by the **accumulation of phasic surprises** after a covert context switch:

```
Covert switch in HMM-2 ground truth
    ↓
Outcomes start defying B_0(d)  [prior was calibrated to old context]
    ↓
High KL surprise on several consecutive trials  [phasic bursts]
    ↓
Eq. 1 update is amplified → B(y) entropy rises  [tonic uncertainty grows]
    ↓
B_0(d) flattens → perceptual decisions become evidence-hungry
    ↓
More observations per trial, slower commits, noisier behavior  [exploration]
    ↓
Correct context eventually dominates B(y)
    ↓
B_0(d) sharpens again → fast decisions return  [exploitation resumes]
```

This is a **detection-reorientation-reacquisition** cycle — the exact phenomenology of the LC-NE phasic/tonic account, but derived purely from the probabilistic structure. The noradrenergic framing was just a biological interpretation of this math.

## Why "Noisy Perceptual Decisions" Is the Right Description

During the high-entropy context phase, the flat `B_0(d)` means the within-trial belief trajectory is almost entirely driven by `P(x_t(k) | d)` — the likelihood. If the generative model isn't confident either (ambiguous images, high `η`), the posterior wanders. An outside observer watching the decision sequence would see:

- Inconsistent choices on similar stimuli
- Longer "deliberation" (more `k` steps before confidence threshold is crossed)
- Occasional reversals within a trial

This looks like _noise_ behaviorally, but it's **rational uncertainty propagation** — the system correctly representing that it doesn't know what context it's in, and therefore can't commit to a prior-driven fast decision. The "noise" is the explore signal.

## The Homeostatic Part

What makes this homeostatic rather than just adaptive is the **self-limiting property** of the KL gain:

- As `B(y)` uncertainty rises → `B_0(d)` flattens → KL per trial _decreases_ (a flat prior can't be surprised much by any outcome) → tonic update slows
- As `B(y)` converges → `B_0(d)` sharpens → KL per trial _increases on violated trials_ → tonic update reactivates only when needed

The system has a natural **equilibrium uncertainty** — not zero (which would make it brittle to context switches) and not maximum (which would make it permanently exploratory). The equilibrium is set by `τ` (how often the context actually switches) and `η` (how informative the observations are). These are environmental parameters, not tuning knobs you impose on the learner.

This is the piece that was completely invisible in `src/` — not because the code was wrong about it but because the heuristics bypassed the mechanism entirely, so the emergent behavior never had a chance to appear.

## Implication for Evaluation

This gives you a precise and non-trivial testable prediction for Phase 0 / Phase 1:

**After a covert context switch, decision accuracy should _transiently dip_ before recovering** — not because the model is broken, but because it correctly detects uncertainty and explores. The dip depth and recovery rate should be parametrically controlled by `τ` and `η`. A model that never dips (like the hardcoded heuristic version) is **overfit to the training context** and will fail on a new one. A model that dips and recovers is demonstrating the homeostatic mechanism.

That dip-and-recovery curve is your signature result — the thing you plot to show the model is doing what you claim. It's also directly analogous to the psychophysical adaptation curves that motivated the LC-NE account in the first place, which gives you a clean bridge to the neuroscience literature without the code needing to say anything about noradrenaline.

---

# remember though that noradrenergic tone is not directional. tonic NE here is would become elevated when there was high uncertainty about which regime the task in. kind of like a temperature signal. so in fact, during these high contextual uncertainty periods, the effect it would have on the perceptual layer was more akin to diminishing the amount of evidence before a decision was made, leading to less well informed decisions and more random decision-making behavior. this randomness _was_ the exploration regime in response to persistent dips in performance. the temperature signal had the effect of destabilizing existing beliefs and making them labile by implementing a different behavioral policy where cognition is diminished in some sense, consistent with high noradrenergic tone.

This is an important correction — and it changes the computational character of the coupling significantly.

## Tonic NE as Temperature, Not Directional Gain

The distinction you're drawing:

- **What I described**: high context uncertainty → flat `B_0(d)` → evidence-hungry perceptual decisions → _more_ observations before committing → _better informed_ but slower decisions
- **What you're describing**: high tonic NE → temperature signal → _truncates_ evidence accumulation → decisions made on _less_ evidence → more random, less informed

These are opposite effects on decision quality during the exploration regime. The first would make the system a careful explorer. The second makes it a **stochastic resetter** — deliberately degrading decision quality to escape a local belief attractor.

## The Mechanism, Precisely

Tonic NE elevation doesn't make the perceptual layer more sensitive to evidence — it makes it **less patient with evidence**. In terms of the within-trial dynamics:

The belief accumulation in Eq. 3 runs for `k` steps before a decision. The effective stopping rule under high tonic NE is something like a **lower evidence threshold** or equivalently **fewer `k` steps before committing** — but since each individual `x_t(k)` is noisy, committing early means the posterior hasn't had time to concentrate. The decision is made from a high-entropy perceptual posterior.

In terms of the KL signal this generates:

$$
\text{KL}(B(d \mid x_t(1:k_{\text{short}})) \;\|\; B_0(d))
$$

is _small_ — not because the prior was correct, but because the posterior didn't move far from the prior due to truncated accumulation. This is crucial: **high tonic NE suppresses the phasic KL signal**, which means the context update in Eq. 1 also gets damped. The system isn't learning efficiently during this phase — it's churning.

## Why This Is the Right Computational Analog

This maps cleanly to the biological account:

|                       | Low tonic NE                           | High tonic NE                      |
| :-------------------- | :------------------------------------- | :--------------------------------- |
| Evidence accumulation | Full `K` steps, posterior concentrates | Truncated, posterior stays diffuse |
| Decision quality      | Well-informed, prior-biased            | Noisy, near-random                 |
| KL surprise signal    | Sharp — large when prior violated      | Suppressed — posterior didn't move |
| Context update        | Responsive to violations               | Damped                             |
| Behavioral policy     | Exploit current context model          | Stochastic, labile                 |
| Function              | Stable performance in known regime     | Escape belief attractors           |

The tonic elevation is a **destabilizer of existing beliefs** — exactly as you described. It's not exploring intelligently in a directed sense. It's introducing enough randomness that the system can escape a miscalibrated context model it would otherwise be stuck in, because the phasic KL signal alone might not be enough to overcome a very confident (but now wrong) `B(y)`.

## The Coupling Revision

This changes how tonic NE enters the model. It's not a gain on the context update — it's a **temperature parameter on the perceptual stopping rule**. More precisely:

**Low tonic (confident context):** Evidence threshold `θ` is high — accumulate until `B(d | x_t(1:k)) > θ` for some `k ≤ K`. Decision is well-supported.

**High tonic (uncertain context):** `θ` drops, or equivalently the effective `K` shrinks — commit after fewer observations. Decision is made from a noisier posterior.

The tonic NE level sets `θ`, and `θ` is driven by the entropy of `B(y(t))`:

$$
\theta(t) \propto 1 - H(B(y(t)))
$$

High entropy `B(y)` → low threshold → early truncation → noisy decisions → random exploration. Low entropy `B(y)` → high threshold → full accumulation → sharp decisions → exploitation. This is your closed-form phasic-tonic coupling — `H(B(y(t)))` is the tonic signal, and it gates the perceptual stopping rule.

## The Homeostatic Loop, Corrected

```
Covert context switch
    ↓
Outcomes defy B_0(d) → phasic KL bursts
    ↓
Eq. 1 updates B(y) → entropy H(B(y)) rises  [tonic NE elevates]
    ↓
θ(t) drops → perceptual decisions truncated early  [cognition "diminished"]
    ↓
Decisions become near-random → performance dips further
    ↓
Random decisions sample the new context's outcomes
    ↓
Some of those outcomes update B(y) toward the new regime
    ↓
H(B(y)) begins to fall → θ(t) rises → decisions improve
    ↓
Exploitation resumes in new context
```

The performance dip is now **deeper and more abrupt** than in my previous description — the system doesn't carefully probe the new context, it thrashes. Recovery happens because even random sampling eventually produces outcomes consistent with the new context, which drives `B(y)` toward the correct new regime and entropy back down.

## What This Means for the Testable Signature

The dip-and-recovery curve is now asymmetric in a specific way: the **descent is fast** (tonic rises quickly once phasic bursts accumulate) and the **recovery is gradual** (random sampling of the new context is inefficient). The recovery rate is controlled by how distinct the new context is — if `P(outcome | new context)` is very different from `P(outcome | old context)`, even random decisions quickly accumulate evidence for the new regime. If the contexts are similar, recovery is slow.

That asymmetry — fast descent, slow recovery — is a specific prediction you can measure and is consistent with the empirical LC-NE literature. It's also the thing that distinguishes your model from a standard particle filter or Kalman smoother, which would show symmetric adaptation curves.

---

# yes i believe in my original work the initial tonic signal tone at the outset of a trial shifted the perceptual decision making decision threshold. it was a standard race to the finish evidence accumulation and the the threshold was either an adjustment on the Y axis or X axis, maybe you can tell me from this old code

Good — I have the full original MATLAB. This is definitive. Let me tell you exactly what's there.

## The Answer: It's a Y-axis Threshold

`theta = [.1 .9]` is a **fixed symmetric boundary on the belief value itself** — not on accumulated evidence, not on the number of steps. The stopping rule is:[^8_1]

```matlab
while B_d_Rk2(1,k) > theta(1) & B_d_Rk2(1,k) < theta(2)
```

The accumulator runs as long as `B(d=L | x_t(1:k))` stays between 0.1 and 0.9. The race stops the moment either class belief crosses a **horizontal line in probability space** — that's the Y-axis. [^8_1]

## What This Means for the Tonic Coupling

Here's the key insight from reading the whole file: **in this version, `theta` is not yet modulated by tonic NE**. The tonic signal is computed at trial end:

```matlab
TonicNE(t) = 1 - max(B_yt_R2(:,t));
```

...which is `1 - max(B(y(t)))` — exactly the Yu \& Dayan 2005 formulation: tonic NE = 1 minus the confidence in the most probable context. But `theta` stays fixed at `[.1 .9]`. The coupling you described — where tonic NE shifts the threshold — **is the unimplemented extension** of this code. This version computes `TonicNE` as a readout but doesn't feed it back into `theta`.[^8_1]

## What the Extension Looks Like

The architecture is already set up for it. The natural completion is:

```matlab
% At trial onset, set threshold from tonic NE at t-1
theta_tonic = [TonicNE(t-1)/2, 1 - TonicNE(t-1)/2];

% Then the while loop uses theta_tonic instead of fixed theta
while B_d_Rk2(1,k) > theta_tonic(1) & B_d_Rk2(1,k) < theta_tonic(2)
```

When `TonicNE` is low (confident context, e.g. 0.05): `theta_tonic = [0.025, 0.975]` — boundaries are far apart, the belief must become very extreme before stopping, meaning **more evidence required**. Wait — that's backwards from what you described.

Actually the correct direction is the opposite mapping:

```matlab
theta_tonic(1) = 0.5 - (1 - TonicNE(t-1)) * 0.4;   % lower bound rises toward 0.5
theta_tonic(2) = 0.5 + (1 - TonicNE(t-1)) * 0.4;   % upper bound falls toward 0.5
```

High `TonicNE` (uncertain context) → bounds **collapse toward 0.5** → the belief doesn't need to travel far to hit a boundary → **early stopping on weak evidence** → noisy decisions. Low `TonicNE` → bounds push out to `[.1, .9]` → full evidence accumulation → sharp decisions. That's the Y-axis modulation you described.[^8_1]

## The Other Important Finding: `B_d_Rk2(:,1)` Is the Top-Down Bias

This line at trial onset:[^8_1]

```matlab
B_d_Rk2(:,1) = p_rt_yt_2' * B_yt_R2(:,t-1);
```

This is the **starting point** of the drift-diffusion process — the belief at `k=1` before any within-trial observations. It's the marginalized prior over `d` given last trial's context belief `B(y(t-1))`. So the top-down bias from context operates on the **X-axis** (starting position of the drift), not the Y-axis. The starting point shifts toward whichever direction the context predicts.

So your original model actually had **both axes in play**:

| Axis                        | Mechanism                                  | Driven by                                  |
| :-------------------------- | :----------------------------------------- | :----------------------------------------- |
| **X-axis (starting point)** | Prior biases where the drift begins        | Context belief `B(y(t-1))` via `p_rt_yt_2` |
| **Y-axis (threshold)**      | Tonic NE collapses the decision boundaries | `TonicNE(t-1)` = `1 - max(B(y(t-1)))`      |

X-axis is the directional top-down bias (which direction the context predicts). Y-axis is the non-directional temperature signal (how much evidence to demand before deciding). Both come from `B(y)` but carry different information — the mean drives the starting point, the entropy drives the threshold. That's the complete picture your original code was building toward.
<span style="display:none">[^8_2]</span>

<div align="center">⁂</div>

[^8_1]: bayesianlearner3.m

[^8_2]: bayesianlearner-2.txt

---

# that rings a bell. but these combined effects on perceptual decision making from top-down bias and confidence are the crux of my coupled timescale model

Yes — and now that we have the original MATLAB as ground truth, we can state this precisely.

## The Crux, Formally

The context belief `B(y(t-1))` does **two distinct things** to the perceptual layer at the onset of every trial, simultaneously:

**1. Its mean (expected direction) shifts the starting point:**

$$
B_0(d) = \sum_y P(d \mid y) \cdot B(y(t-1))
$$

This is the directional bias — the drift begins off-center, tilted toward whichever direction the current context favors. A strong, correct context prior gives the accumulator a head start. A strong, _wrong_ prior puts it behind.

**2. Its entropy (confidence) sets the decision threshold:**

$$
\theta(t) = f\left(1 - \max_y B(y(t-1))\right)
$$

This is the non-directional temperature — how far the belief needs to travel before the decision is committed. High confidence → wide bounds → more evidence demanded. High uncertainty → narrow bounds → early commitment on weak evidence.

These are **separable effects of the same belief state**, which is what makes the coupling elegant. You don't need two separate signals. `B(y(t-1))` fully determines both the perceptual starting point and the decision threshold.

## Why the Combination Is the Contribution

Each effect alone is not novel:

- Starting point bias from prior → standard Bayesian drift-diffusion, well-known
- Threshold modulation from uncertainty → related to Yu \& Dayan 2005, also known

What is not standard is that **both are derived from the same hierarchical belief**, and that belief is itself being updated by the outcomes of the very decisions it's shaping. The loop is:

```
B(y(t-1))
    ├─→ starting point of B_d accumulator  [directional, via mean]
    └─→ width of decision threshold θ(t)   [non-directional, via entropy]
              ↓
    Perceptual decision d̂(t) + RT(t)
              ↓
    Feedback R(t) observed
              ↓
    B(y(t)) updated via Eq. 1
              ↓
    TonicNE(t) = 1 - max(B(y(t)))  [readout, feeds next trial]
```

The loop has a **self-stabilizing** and a **self-destabilizing** mode in the same mechanism. When `B(y)` is confident and correct, the starting point gives a head start _and_ the wide threshold demands confirmation — decisions are fast, accurate, and the feedback mostly reinforces the existing context belief. When `B(y)` becomes uncertain after a context switch, the starting point becomes unreliable _and_ the narrow threshold means decisions commit before enough evidence accumulates — accuracy drops, behavior looks random, but the feedback from even these noisy decisions is what drives `B(y)` toward the new regime.

## What This Means for `src_new/`

The architecture now has a very clean interface contract. At trial onset, `ContextLearner` passes exactly **one object** to `PerceptualLearner`:

```python
@dataclass
class TrialOnsetSignal:
    starting_point: np.ndarray   # B_0(d) — shape (2,), sums to 1
                                  # = p_rt_yt_2.T @ B_yt (directional prior)
    threshold: float              # θ — scalar in (0, 0.5)
                                  # = f(1 - max(B_yt)), collapses toward 0.5 as TonicNE rises
```

`PerceptualLearner` doesn't need to know anything about contexts, regimes, or history. It just runs the while-loop accumulator from `starting_point` until either belief crosses `[threshold, 1-threshold]`. At trial end it returns `choice` and `RT` — and separately the final posterior `B_d_final` which feeds the KL surprise computation back up to `ContextLearner`.

The entire phasic-tonic coupling lives in the handoff between those two objects — `TrialOnsetSignal` going down, `B_d_final` coming back up. Everything else is implementation detail. That's the architectural core of `src_new/`.

---

# Lets generate a correct and concise readme doc capturing the formalism of my model so i have it down in writing unambiguously. because my model is not a standard adaptive bayesian setup, its been very difficult to get the concepts through to my assistants who always want to fit it to something they know when they dont really have a reference pint for what im talking aobut

The document is ready. Here's what it captures and why it's structured the way it is:

**What's in it:**

- The full three-level generative structure (environment → stimulus → observations) with equations numbered for reference
- Equations (1)–(7) covering context update, tonic NE definition, trial-onset prior, within-trial accumulation, threshold rule, threshold modulation, and phasic KL surprise — all derived from the MATLAB ground truth[^10_1]
- The bidirectional coupling table making explicit that mean of `B(y)` drives the X-axis (starting point) and entropy drives the Y-axis (threshold) — two separable effects, one belief state
- The emergent explore/exploit mechanism written as a consequence, not a policy
- The self-regulating KL suppression property that prevents runaway tonic uncertainty
- A contrast table distinguishing it from standard hierarchical Bayes and RL models — specifically for the benefit of future assistants who will try to map it onto something familiar
- The interface contract (`TrialOnsetSignal`) as the architectural anchor for `src_new/`

**The last section** (Key Distinctions) is intentionally written as a firewall against the exact problem you described — assistants collapsing it into a known framework. When you hand this to a new session, point them to that table first.

<div align="center">⁂</div>

[^10_1]: bayesianlearner3.m
