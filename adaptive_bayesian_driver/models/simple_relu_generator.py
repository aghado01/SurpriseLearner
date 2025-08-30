import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

class Simple2LayerReLU(nn.Module):
    """
    Simple 2-layer ReLU generator for fork intersection scenes.

    Architecture matches Voroninski's 2-layer approach while being
    pre-trained on basic oriented grating patterns.
    """

    def __init__(self, latent_dim: int = 8, output_dim: int = 4096,
                 hidden_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )

        # Initialize for grating generation
        self._pretrain_on_gratings()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Generate scene from latent code"""
        return self.network(z)

    def _pretrain_on_gratings(self):
        """Pre-train on basic oriented grating patterns"""
        print("Pre-training generator on oriented gratings...")

        # Generate training patterns
        n_patterns = 200
        patterns = []
        latent_codes = []

        for _ in range(n_patterns):
            # Random grating parameters
            orientation = np.random.choice([45, 135]) + np.random.normal(0, 10)
            frequency = 0.2 + np.random.uniform(-0.1, 0.1)
            phase = np.random.uniform(0, 2*np.pi)

            # Generate pattern
            pattern = self._create_grating(64, 64, orientation, frequency, phase)
            patterns.append(pattern.flatten())

            # Create corresponding latent code
            z = torch.randn(self.latent_dim)
            latent_codes.append(z)

        patterns = torch.stack(patterns)
        latent_codes = torch.stack(latent_codes)

        # Training loop
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01)

        for epoch in range(100):
            optimizer.zero_grad()

            # Forward pass
            reconstructions = self.forward(latent_codes)
            loss = nn.MSELoss()(reconstructions, patterns)

            # Backward pass
            loss.backward()
            optimizer.step()

            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    def _create_grating(self, h: int, w: int, orientation: float,
                       frequency: float, phase: float) -> torch.Tensor:
        """Create oriented grating pattern"""
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')

        # Rotate coordinates
        angle_rad = np.radians(orientation)
        x_rot = x * np.cos(angle_rad) + y * np.sin(angle_rad)

        # Create grating
        grating = 0.5 + 0.3 * torch.sin(2 * np.pi * frequency * x_rot + phase)

        return grating

    def optimize_latent(self, target_scene: torch.Tensor,
                       n_steps: int = 50, lr: float = 0.1) -> torch.Tensor:
        """Optimize latent code to reconstruct target scene"""
        target_flat = target_scene.flatten()

        # Initialize latent code
        z_opt = torch.randn(1, self.latent_dim, requires_grad=True)
        optimizer = torch.optim.Adam([z_opt], lr=lr)

        for step in range(n_steps):
            reconstruction = self.forward(z_opt).flatten()
            loss = nn.MSELoss()(reconstruction, target_flat)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        return z_opt.detach()

    def compute_reconstruction_error(self, scene: torch.Tensor) -> float:
        """Compute reconstruction error for surprise detection"""
        z_optimal = self.optimize_latent(scene)
        reconstruction = self.forward(z_optimal).view(scene.shape)
        error = torch.norm(scene - reconstruction).item()
        return error
