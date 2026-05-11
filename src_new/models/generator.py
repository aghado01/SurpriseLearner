"""
Expansive ReLU generator — visual scene generative model.

Architecture: k << n_1 << n  (latent dim < hidden < output).
Satisfies the Voroninski measurement complexity property: O(k) observations
suffice to uniquely identify the latent code given the network weights.

This module exposes a LikelihoodFn-compatible interface for use with
PerceptualAccumulator.  The likelihood is computed via latent optimization:
  log P(x | d) ≈ -||x - G_d(z*)||²
where z* = argmin_z ||x - G_d(z)||².

Task acquisition status: generator is NOT yet direction-conditioned.
Both directions share one generator → likelihood is flat (log P(x|d=L) = log P(x|d=R)).
Replace with DirectionalGenerator once supervised/deep-teaching corpus is available.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .perceptual import LikelihoodFn


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

class ExpansiveReLUGenerator(nn.Module):
    """
    Two-layer ReLU network mapping latent codes to scene reconstructions.

    Dimensionality: latent_dim → hidden_dim → output_dim
    with latent_dim << hidden_dim << output_dim (expansive/overcomplete).

    Parameters
    ----------
    latent_dim : int
        k — latent space dimension.  Reconstruction requires O(k) measurements.
    output_dim : int
        Flattened output scene dimension (e.g., 64*64 = 4096).
    hidden_dim : int
        n_1 — intermediate width.  Should satisfy latent_dim < hidden_dim < output_dim.
    """

    def __init__(
        self,
        latent_dim: int = 8,
        output_dim: int = 4096,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z)

    def pretrain_on_gratings(
        self,
        n_patterns: int = 200,
        n_epochs: int = 100,
        lr: float = 0.01,
        verbose: bool = False,
    ) -> None:
        """Pre-train on random oriented gratings.

        Trains the generator to reproduce grating patterns at ±45° orientations
        before task data is available.  Provides a structured latent space as
        initialization for latent optimization during inference.
        """
        patterns: list[torch.Tensor] = []
        latent_codes: list[torch.Tensor] = []
        h = w = int(self.output_dim ** 0.5)

        for _ in range(n_patterns):
            orientation = np.random.choice([45.0, 135.0]) + np.random.normal(0, 10)
            frequency = 0.2 + np.random.uniform(-0.1, 0.1)
            phase = np.random.uniform(0, 2 * np.pi)
            pattern = _make_grating(h, w, orientation, frequency, phase)
            patterns.append(pattern.flatten())
            latent_codes.append(torch.randn(self.latent_dim))

        X = torch.stack(patterns)
        Z = torch.stack(latent_codes)

        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        for epoch in range(n_epochs):
            optimizer.zero_grad()
            loss = loss_fn(self.forward(Z), X)
            loss.backward()
            optimizer.step()
            if verbose and epoch % 20 == 0:
                print(f"pretrain epoch {epoch}: loss={loss.item():.4f}")

    def optimize_latent(
        self,
        target: torch.Tensor,
        n_steps: int = 50,
        lr: float = 0.1,
    ) -> torch.Tensor:
        """Find z* = argmin_z ||target - G(z)||².

        Returns optimized latent code (1, latent_dim) detached from graph.
        """
        target_flat = target.flatten().detach()
        z = torch.randn(1, self.latent_dim, requires_grad=True)
        opt = torch.optim.Adam([z], lr=lr)
        loss_fn = nn.MSELoss()

        for _ in range(n_steps):
            opt.zero_grad()
            loss_fn(self.forward(z).flatten(), target_flat).backward()
            opt.step()

        return z.detach()

    def reconstruction_error(self, scene: torch.Tensor) -> float:
        """||scene - G(z*)||  — latent optimization reconstruction error."""
        z_star = self.optimize_latent(scene)  # gradient tracking needed during optim
        with torch.no_grad():
            recon = self.forward(z_star).view(scene.shape)
        return float(torch.norm(scene - recon).item())

    def log_likelihood(self, scene: torch.Tensor) -> float:
        """log P(x) ≈ -reconstruction_error(x).

        Treats MSE reconstruction error as negative log-likelihood under a
        Gaussian observation model.  Not direction-conditioned until task
        acquisition is complete.
        """
        return -self.reconstruction_error(scene)


# ---------------------------------------------------------------------------
# Direction-conditional interface
# ---------------------------------------------------------------------------

class DirectionalGenerator:
    """
    Wraps one or two generators to provide direction-conditional log P(x | d).

    Two modes:
      shared   — one generator for both directions (placeholder, flat likelihood)
      separate — one generator per direction (task-acquisition complete)

    Parameters
    ----------
    generator_L : ExpansiveReLUGenerator
        Generator for direction 0 (L).
    generator_R : ExpansiveReLUGenerator or None
        Generator for direction 1 (R).  If None, generator_L is shared.
    """

    def __init__(
        self,
        generator_L: ExpansiveReLUGenerator,
        generator_R: ExpansiveReLUGenerator | None = None,
    ) -> None:
        self._gens = [generator_L, generator_R if generator_R is not None else generator_L]

    def log_p_obs_given_direction(self, scene: torch.Tensor, direction_index: int) -> float:
        """log P(x | d=direction_index).  direction_index: 0=L, 1=R."""
        return self._gens[direction_index].log_likelihood(scene)

    def as_likelihood_fn(self) -> LikelihoodFn:
        """Return a LikelihoodFn compatible with PerceptualAccumulator.

        The returned callable expects `observation` to be a torch.Tensor
        (shape H×W or flat) and returns log P(x | d=direction_index).
        """
        def fn(observation: Any, direction_index: int) -> float:
            if not isinstance(observation, torch.Tensor):
                observation = torch.tensor(observation, dtype=torch.float32)
            return self.log_p_obs_given_direction(observation, direction_index)
        return fn


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_generator(
    latent_dim: int = 8,
    output_dim: int = 4096,
    hidden_dim: int = 32,
    pretrain: bool = False,
    pretrain_kwargs: dict | None = None,
) -> ExpansiveReLUGenerator:
    """Build an ExpansiveReLUGenerator, optionally pretraining on gratings."""
    gen = ExpansiveReLUGenerator(latent_dim=latent_dim, output_dim=output_dim, hidden_dim=hidden_dim)
    if pretrain:
        gen.pretrain_on_gratings(**(pretrain_kwargs or {}))
    return gen


def flat_direction_likelihood() -> LikelihoodFn:
    """Return the flat placeholder likelihood (log P = 0 for all d).

    Drop-in for PerceptualAccumulator until DirectionalGenerator is ready.
    Identical to _flat_likelihood in perceptual.py — exposed here so callers
    can import from generator without knowing the internal default.
    """
    def fn(observation: Any, direction_index: int) -> float:
        return 0.0
    return fn


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _make_grating(
    h: int, w: int, orientation: float, frequency: float, phase: float
) -> torch.Tensor:
    """Oriented sinusoidal grating, values in [0.2, 0.8]."""
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                           torch.arange(w, dtype=torch.float32), indexing="ij")
    angle = float(np.radians(orientation))
    x_rot = x * np.cos(angle) + y * np.sin(angle)
    return 0.5 + 0.3 * torch.sin(2 * np.pi * frequency * x_rot + phase)
