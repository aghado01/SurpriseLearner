"""Fork intersection scene generator for the adaptive Bayesian driving task.

Generates continuous sequences of fork intersection scenes with time-varying
left/right bias, danger signs, and oriented grating bars for the avoidance task.
"""

import logging
from typing import Any

import numpy as np
import torch

from .volatility_controller import VolatilityController

logger = logging.getLogger(__name__)


class ForkIntersectionGenerator:
    """
    Generates continuous fork intersection scenes with danger avoidance task.

    Key Features:
    - Yellow background = danger sign (apply avoidance rule)
    - White background = safe (follow bar direction)
    - Time-varying left/right bias driven by VolatilityController
    - Oriented grating bars with controllable perceptual difficulty
    - Self-contained rendering via torch tensor operations (no PIL dependency)
    """

    def __init__(self, config: dict[str, Any]):
        """
        Initialize fork intersection generator.

        Args:
            config: Configuration dictionary with sections:
                - visual_parameters: scene_size, orientations, difficulties
                - task_parameters: danger_probability
                - volatility_parameters: hazard_rate, tau_drift, bias_extremes
        """
        self.config = config
        self.volatility = VolatilityController(config)

        # Visual parameters
        self.scene_size: tuple[int, int] = config["visual_parameters"]["scene_size"]
        self.orientations: list[float] = config["visual_parameters"]["orientations"]
        self.difficulties: list[float] = config["visual_parameters"]["difficulties"]

        # Task parameters
        self.danger_prob: float = config["task_parameters"]["danger_probability"]

        # Step counter for VolatilityController.update() calls
        self._step: int = 0

        logger.info(
            "Initialized ForkIntersectionGenerator: scene_size=%s, danger_prob=%.3f",
            self.scene_size,
            self.danger_prob,
        )

    def generate_continuous_sequence(self, length: int) -> dict[str, Any]:
        """
        Generate a continuous sequence of fork intersection scenes.

        Args:
            length: Number of time steps to generate.

        Returns:
            Dictionary with keys:
                - scenes: torch.Tensor of shape (length, H, W), values in [0, 1]
                - metadata: list of per-step scene parameter dicts
                - bias_history: list of recorded current_bias values
        """
        scenes: list[torch.Tensor] = []
        metadata: list[dict[str, Any]] = []

        for _ in range(length):
            volatility_state = self.volatility.update(step=self._step)
            self._step += 1

            current_bias: float = volatility_state["current_bias"]
            scene_data = self._generate_scene_parameters(current_bias)
            scene_image = self._render_fork_scene(scene_data)

            scenes.append(scene_image)
            metadata.append(scene_data)

        return {
            "scenes": torch.stack(scenes),
            "metadata": metadata,
            "bias_history": list(self.volatility.bias_history),
        }

    def _generate_scene_parameters(self, current_bias: float) -> dict[str, Any]:
        """
        Generate parameters for a single scene.

        Args:
            current_bias: Current P(left cue) from the volatility controller.

        Returns:
            Scene parameter dictionary.
        """
        left_cue = bool(np.random.random() < current_bias)
        danger_present = bool(np.random.random() < self.danger_prob)

        difficulty_idx = int(np.random.choice(len(self.difficulties)))
        difficulty = self.difficulties[difficulty_idx]

        # Avoidance rule: danger inverts the cue meaning
        if danger_present:
            correct_action = "right" if left_cue else "left"
        else:
            correct_action = "left" if left_cue else "right"

        return {
            "left_cue": left_cue,
            "danger_present": danger_present,
            "difficulty": difficulty,
            "difficulty_idx": difficulty_idx,
            "correct_action": correct_action,
            "current_bias": current_bias,
            "scene_type": "danger" if danger_present else "safe",
        }

    def _render_fork_scene(self, scene_data: dict[str, Any]) -> torch.Tensor:
        """
        Render a fork intersection scene as a 2-D float tensor.

        Args:
            scene_data: Parameter dict from _generate_scene_parameters.

        Returns:
            Greyscale scene tensor of shape (H, W), values in [0, 1].
        """
        h, w = self.scene_size
        scene = torch.zeros((h, w))

        # Background brightness encodes context: bright = danger, mid = safe
        background_intensity = 0.8 if scene_data["danger_present"] else 0.4
        scene.fill_(background_intensity)

        scene = self._draw_fork_intersection(scene)
        scene = self._draw_oriented_bars(scene, scene_data)

        return scene

    def _draw_fork_intersection(self, scene: torch.Tensor) -> torch.Tensor:
        """
        Draw a basic Y-shaped fork intersection on the scene tensor.

        Args:
            scene: Existing scene tensor to draw onto.

        Returns:
            Updated scene tensor.
        """
        h, w = scene.shape
        cx, cy = w // 2, h // 2

        # Main stem — bottom vertical road segment
        scene[cy : h - 5, cx - 2 : cx + 2] = 0.1

        # Left fork — upper-left diagonal
        for i in range(cy):
            offset = int((cy - i) * 0.5)
            x_start = max(0, cx - offset - 1)
            x_end = cx - offset + 1
            if x_start < x_end:
                scene[i, x_start:x_end] = 0.1

        # Right fork — upper-right diagonal
        for i in range(cy):
            offset = int((cy - i) * 0.5)
            x_start = cx + offset - 1
            x_end = min(w, cx + offset + 1)
            if x_start < x_end:
                scene[i, x_start:x_end] = 0.1

        return scene

    def _draw_oriented_bars(
        self, scene: torch.Tensor, scene_data: dict[str, Any]
    ) -> torch.Tensor:
        """
        Draw an oriented grating patch at the fork centre indicating turn direction.

        Orientation is selected from self.orientations and perturbed by Gaussian noise
        scaled by the current difficulty level.

        Args:
            scene: Existing scene tensor to draw onto.
            scene_data: Scene parameters (left_cue, difficulty).

        Returns:
            Updated scene tensor with grating patch overlaid.
        """
        h, w = scene.shape
        cx, cy = w // 2, h // 2

        base_orientation: float = (
            self.orientations[0] if scene_data["left_cue"] else self.orientations[1]
        )
        noise_std = float(scene_data["difficulty"]) * 15.0  # degrees
        actual_orientation = base_orientation + float(np.random.normal(0, noise_std))

        bar_size = 16
        y_coords, x_coords = torch.meshgrid(
            torch.arange(bar_size, dtype=torch.float32),
            torch.arange(bar_size, dtype=torch.float32),
            indexing="ij",
        )

        angle_rad = float(np.radians(actual_orientation))
        x_rot = x_coords * float(np.cos(angle_rad)) + y_coords * float(
            np.sin(angle_rad)
        )

        frequency = 0.3
        grating = 0.5 + 0.3 * torch.sin(2 * np.pi * frequency * x_rot)

        y0 = cy - bar_size // 2
        y1 = y0 + bar_size
        x0 = cx - bar_size // 2
        x1 = x0 + bar_size

        scene[y0:y1, x0:x1] = grating

        return scene

    def reset(self) -> None:
        """Reset generator state and underlying volatility controller."""
        self.volatility.reset()
        self._step = 0
        logger.info("Reset ForkIntersectionGenerator")
