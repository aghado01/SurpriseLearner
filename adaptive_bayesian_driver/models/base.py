"""
Base model classes for the adaptive Bayesian driver.

Reconstructed from PYC bytecode analysis (src/models/__pycache__/base.cpython-313.pyc).
Classes recovered: BaseModel, GenerativeModel, Simple2LayerReLU (VAE variant),
                   VariationalAutoencoder, ConvolutionalVAE, ParticleFilter.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class BaseModel(nn.Module):
    """
    Abstract base class for all models.

    Key Features:
    - Automatic CUDA / CPU device management
    - Common forward / loss / tensor-move interface
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        raise NotImplementedError

    def compute_loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the loss for training."""
        raise NotImplementedError

    def to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """Move tensor to the appropriate device."""
        return tensor.to(self.device)


class GenerativeModel(BaseModel):
    """
    Abstract generative model with encode / decode / reconstruct interface.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """Generate data from latent code."""
        raise NotImplementedError

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode data to latent space."""
        raise NotImplementedError

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input through encode-decode cycle."""
        z = self.encode(x)
        return self.generate(z)


class Simple2LayerReLU(GenerativeModel):
    """
    Simple 2-layer ReLU generator for fork intersection scenes.

    Key Features:
    - Lightweight two-layer architecture matching Voroninski's approach
    - Pre-trained on basic oriented grating patterns
    - Supports latent optimisation for reconstruction error computation
    """

    def __init__(self, latent_dim: int = 8, output_dim: int = 4096,
                 hidden_dim: int = 32):
        config: Dict[str, Any] = {
            'latent_dim': latent_dim,
            'output_dim': output_dim,
            'hidden_dim': hidden_dim,
        }
        super().__init__(config)
        self.latent_dim = latent_dim
        self.output_dim = output_dim

        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Generate output from latent code."""
        return self.network(z)

    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """Generate output from latent code."""
        return self.forward(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent space (via optimisation)."""
        return self.optimize_latent(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent code to output."""
        return self.forward(z)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input."""
        z = self.encode(x)
        return self.decode(z)

    def compute_reconstruction_error(self, x: torch.Tensor) -> float:
        """Compute reconstruction error."""
        with torch.no_grad():
            z = self.optimize_latent(x)
            recon = self.decode(z).view(x.shape)
            return torch.norm(x - recon).item()

    def optimize_latent(self, target: torch.Tensor,
                        n_steps: int = 50, lr: float = 0.1) -> torch.Tensor:
        """Optimise latent code to reconstruct target."""
        target_flat = target.flatten().detach()
        z = torch.randn(1, self.latent_dim, requires_grad=True,
                        device=self.device)
        optimizer = torch.optim.Adam([z], lr=lr)
        for _ in range(n_steps):
            recon = self.forward(z).flatten()
            loss = F.mse_loss(recon, target_flat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return z.detach()

    def compute_loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute reconstruction loss."""
        return F.mse_loss(output, target)


class VariationalAutoencoder(GenerativeModel):
    """
    Variational autoencoder for scene encoding.

    Key Features:
    - Reparameterisation trick for differentiable sampling
    - Combined reconstruction + KL-divergence loss
    - Latent codes as inputs to surprise detection
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        latent_dim = config['latent_dim']
        input_dim = config['input_dim']
        hidden_dim = config.get('hidden_dim', 128)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent code to output."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through VAE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """Generate data from latent code."""
        return self.decode(z)

    def compute_loss(self, output: torch.Tensor, target: torch.Tensor,
                     mu: Optional[torch.Tensor] = None,
                     logvar: Optional[torch.Tensor] = None) -> torch.Tensor:  # type: ignore[override]
        """Compute VAE loss (reconstruction + KL divergence)."""
        recon_loss = F.binary_cross_entropy(output, target, reduction='sum')
        if mu is not None and logvar is not None:
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            return recon_loss + kl_loss
        return recon_loss


class ConvolutionalVAE(GenerativeModel):
    """
    Convolutional VAE for image-based scene encoding.

    Key Features:
    - Convolutional encoder / decoder for spatial structure
    - Compatible with fork intersection scene images
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.latent_dim = config['latent_dim']
        self.image_size = config.get('image_size', 64)
        self.channels = config.get('channels', 1)

        # Encoder
        self.enc_conv = nn.Sequential(
            nn.Conv2d(self.channels, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
        )
        enc_flat = 128 * (self.image_size // 8) ** 2
        self.fc_mu = nn.Linear(enc_flat, self.latent_dim)
        self.fc_logvar = nn.Linear(enc_flat, self.latent_dim)

        # Decoder
        dec_flat = 128 * (self.image_size // 8) ** 2
        self.fc_dec = nn.Linear(self.latent_dim, dec_flat)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, self.channels, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Encode input to latent distribution parameters."""
        h = self.enc_conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent code to output."""
        s = self.image_size // 8
        h = self.fc_dec(z).view(-1, 128, s, s)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through ConvVAE."""
        mu, logvar = self.encode(x)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std) if self.training else mu
        return self.decode(z), mu, logvar

    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """Generate data from latent code."""
        return self.decode(z)

    def compute_loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute reconstruction loss."""
        return F.binary_cross_entropy(output, target, reduction='sum')


class ParticleFilter:
    """
    Basic particle filter for state estimation.

    Key Features:
    - Standard predict / update loop
    - Weighted mean and covariance estimation
    - Systematic resampling
    """

    def __init__(self, n_particles: int = 100, state_dim: int = 4):
        """
        Initialize particle filter.

        Args:
            n_particles: Number of particles.
            state_dim: Dimensionality of the state space.
        """
        self.n_particles = n_particles
        self.state_dim = state_dim
        self.particles = np.random.randn(n_particles, state_dim)
        self.weights = np.ones(n_particles) / n_particles

    def predict(self, control_input: Optional[np.ndarray] = None) -> None:
        """Prediction step."""
        noise = np.random.randn(self.n_particles, self.state_dim) * 0.1
        self.particles = self.particles + noise

    def update(self, observation: np.ndarray,
               observation_model: Optional[Any] = None) -> None:
        """Update step."""
        if observation_model is not None:
            predicted = observation_model(self.particles)
        else:
            predicted = self.particles[:, :len(observation)]

        diff = observation - predicted
        log_likelihoods = -0.5 * np.sum(diff ** 2, axis=-1)
        self.weights *= np.exp(log_likelihoods - log_likelihoods.max())
        weight_sum = self.weights.sum()
        if weight_sum > 0:
            self.weights /= weight_sum
        else:
            self.weights = np.ones(self.n_particles) / self.n_particles

        eff_n = 1.0 / (self.weights ** 2).sum()
        if eff_n < self.n_particles / 2:
            self._resample()

    def _resample(self) -> None:
        """Resample particles based on weights."""
        positions = (np.arange(self.n_particles) + np.random.uniform()) / self.n_particles
        cumsum = np.cumsum(self.weights)
        indices = np.searchsorted(cumsum, positions)
        self.particles = self.particles[np.clip(indices, 0, self.n_particles - 1)]
        self.weights = np.ones(self.n_particles) / self.n_particles

    def get_state_estimate(self) -> np.ndarray:
        """Get weighted mean state estimate."""
        return np.average(self.particles, weights=self.weights, axis=0)

    def get_covariance(self) -> np.ndarray:
        """Get weighted covariance estimate."""
        mean = self.get_state_estimate()
        diff = self.particles - mean
        return (self.weights[:, None] * diff).T @ diff
