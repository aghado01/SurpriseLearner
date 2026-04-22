"""
Pre-trained ReLU generator using hand-crafted grating patterns.

Provides a generator that is functional from day 1 without any training loop,
using parametric oriented gratings as a prior over scene structure.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class PretrainedReLUGenerator(nn.Module):
    """
    2-layer ReLU generator pre-initialised on oriented grating patterns.

    Key Features:
    - Parametric grating generation (no data-driven training required)
    - Supports orientation and difficulty modulation
    - Compatible with Simple2LayerReLU interface for drop-in usage
    """

    def __init__(self, latent_dim: int = 8, output_dim: int = 4096,
                 hidden_dim: int = 32, scene_size: Tuple[int, int] = (64, 64)):
        """
        Initialize pretrained ReLU generator.

        Args:
            latent_dim: Dimensionality of the latent code.
            output_dim: Flattened output size (height × width).
            hidden_dim: Hidden layer width.
            scene_size: (height, width) of generated scenes.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.scene_size = scene_size

        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

        # Load / craft pretrained weights
        self.W1, self.W2 = self._load_pretrained_weights()
        self._install_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _load_pretrained_weights(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create hand-crafted weights based on basic oriented grating patterns.

        Returns:
            (W1, W2) weight matrices.
        """
        h, w = self.scene_size
        W1 = np.zeros((self.hidden_dim, self.latent_dim))
        W2 = np.zeros((self.output_dim, self.hidden_dim))

        # Encode orientation axes in W1
        for i in range(self.hidden_dim):
            angle = np.pi * i / self.hidden_dim
            W1[i] = np.array([
                np.cos(angle * (j + 1)) for j in range(self.latent_dim)
            ])

        # Encode grating patterns in W2
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        for i in range(self.hidden_dim):
            angle = np.pi * i / self.hidden_dim
            frequency = 0.15 + 0.05 * (i % 4)
            x_rot = x_coords * np.cos(angle) + y_coords * np.sin(angle)
            grating = 0.5 + 0.3 * np.sin(2 * np.pi * frequency * x_rot)
            W2[:, i] = grating.flatten()

        return W1.T, W2.T  # transpose to (latent_dim, hidden_dim) etc.

    def _install_weights(self) -> None:
        """Install crafted weights into network Linear layers."""
        with torch.no_grad():
            w1_t = torch.tensor(self.W1.T, dtype=torch.float32)
            w2_t = torch.tensor(self.W2.T, dtype=torch.float32)
            self.network[0].weight.copy_(w1_t[:self.hidden_dim, :self.latent_dim])
            self.network[2].weight.copy_(w2_t[:self.output_dim, :self.hidden_dim])

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Generate scene from latent code."""
        return self.network(z)

    def generate_pattern(self, orientation: float, difficulty: float) -> np.ndarray:
        """
        Generate a simple parametric oriented grating pattern.

        Args:
            orientation: Bar orientation in degrees.
            difficulty: Noise / occlusion level in [0, 1].

        Returns:
            Flattened float32 array of shape (output_dim,).
        """
        h, w = self.scene_size
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        angle_rad = np.radians(orientation)
        x_rot = x * np.cos(angle_rad) + y * np.sin(angle_rad)
        grating = 0.5 + 0.3 * np.sin(2 * np.pi * 0.15 * x_rot)

        if difficulty > 0:
            noise = np.random.randn(h, w) * difficulty * 0.2
            grating = np.clip(grating + noise, 0.0, 1.0)

        return grating.flatten().astype(np.float32)

    def compute_reconstruction_error(self, scene: torch.Tensor) -> float:
        """Compute reconstruction error via latent optimisation."""
        target = scene.flatten().detach()
        z = torch.randn(1, self.latent_dim, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=0.05)
        for _ in range(30):
            recon = self.forward(z).flatten()
            loss = nn.MSELoss()(recon, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            recon = self.forward(z).flatten()
            return float(torch.norm(target - recon).item())
