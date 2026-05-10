import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Tuple, List
from .volatility_controller import VolatilityController

class ForkIntersectionGenerator:
    """
    Generates continuous fork intersection scenes with danger avoidance task.
    Key Features:
    - Yellow background = danger sign (apply avoidance rule)
    - White background = safe (follow bar direction)
    - Time-varying left/right bias with smooth transitions
    - Transitions driven by hidden volatility p in [-80,80]
    - Oriented bars with controllable difficulty
    """

    def __init__(self, config: Dict):
        self.config = config
        self.volatility = VolatilityController(**config['volatility_parameters'])

        # Visual parameters
        self.scene_size = config['visual_parameters']['scene_size']
        self.orientations = config['visual_parameters']['orientations']  # [45, 135] degrees
        self.difficulties = config['visual_parameters']['difficulties']
        self.danger_color = torch.tensor(config['visual_parameters']['danger_color'])
        self.safe_color = torch.tensor(config['visual_parameters']['safe_color'])

        # Task parameters
        self.danger_prob = config['task_parameters']['danger_probability']

    def generate_continuous_sequence(self, length: int) -> Dict:
        """Generate continuous sequence of fork intersection scenes"""
        scenes = []
        metadata = []

        for step in range(length):
            # Update time-varying bias
            current_bias = self.volatility.update_step()

            # Generate scene components
            scene_data = self._generate_scene_parameters(current_bias)
            scene_image = self._render_fork_scene(scene_data)

            scenes.append(scene_image)
            metadata.append(scene_data)

        return {
            'scenes': torch.stack(scenes),
            'metadata': metadata,
            'bias_history': self.volatility.history
        }

    def _generate_scene_parameters(self, current_bias: float) -> Dict:
        """Generate parameters for single scene"""
        # Sample cue direction based on current bias
        left_cue = np.random.random() < current_bias

        # Sample danger sign presence
        danger_present = np.random.random() < self.danger_prob

        # Sample bar difficulty
        difficulty_idx = np.random.choice(len(self.difficulties))
        difficulty = self.difficulties[difficulty_idx]

        # Determine correct action (avoidance rule)
        if danger_present:
            # Danger + left cue → turn right, danger + right cue → turn left
            correct_action = 'right' if left_cue else 'left'
        else:
            # Safe: follow cue direction
            correct_action = 'left' if left_cue else 'right'

        return {
            'left_cue': left_cue,
            'danger_present': danger_present,
            'difficulty': difficulty,
            'difficulty_idx': difficulty_idx,
            'correct_action': correct_action,
            'current_bias': current_bias,
            'scene_type': 'danger' if danger_present else 'safe'
        }

    def _render_fork_scene(self, scene_data: Dict) -> torch.Tensor:
        """Render fork intersection with oriented bars and background color"""
        h, w = self.scene_size
        scene = torch.zeros((h, w))

        # Set background color based on danger
        if scene_data['danger_present']:
            background_intensity = 0.8  # Yellow (bright)
        else:
            background_intensity = 0.4  # Gray (neutral)

        scene.fill_(background_intensity)

        # Draw fork intersection geometry
        scene = self._draw_fork_intersection(scene)

        # Add oriented bars with difficulty-dependent noise
        scene = self._draw_oriented_bars(scene, scene_data)

        return scene

    def _draw_fork_intersection(self, scene: torch.Tensor) -> torch.Tensor:
        """Draw basic Y-shaped fork intersection"""
        h, w = scene.shape
        center_x, center_y = w // 2, h // 2

        # Main stem (bottom vertical)
        scene[center_y:h-5, center_x-2:center_x+2] = 0.1

        # Left fork (upper left diagonal)
        for i in range(center_y):
            offset = int((center_y - i) * 0.5)
            if center_x - offset >= 0:
                scene[i, max(0, center_x-offset-1):center_x-offset+1] = 0.1

        # Right fork (upper right diagonal)
        for i in range(center_y):
            offset = int((center_y - i) * 0.5)
            if center_x + offset < w:
                scene[i, center_x+offset-1:min(w, center_x+offset+1)] = 0.1

        return scene

    def _draw_oriented_bars(self, scene: torch.Tensor, scene_data: Dict) -> torch.Tensor:
        """Draw oriented gratings indicating turn direction"""
        h, w = scene.shape
        center_x, center_y = w // 2, h // 2

        # Determine bar orientation
        if scene_data['left_cue']:
            base_orientation = self.orientations[0]  # 45 degrees (left-pointing)
        else:
            base_orientation = self.orientations[1]  # 135 degrees (right-pointing)

        # Add difficulty-dependent noise
        noise_std = scene_data['difficulty'] * 15  # degrees
        actual_orientation = base_orientation + np.random.normal(0, noise_std)

        # Generate oriented grating pattern
        bar_size = 16
        y_coords, x_coords = torch.meshgrid(
            torch.arange(bar_size), torch.arange(bar_size), indexing='ij'
        )

        # Rotate coordinates
        angle_rad = np.radians(actual_orientation)
        x_rot = x_coords * np.cos(angle_rad) + y_coords * np.sin(angle_rad)

        # Create grating
        frequency = 0.3
        grating = 0.5 + 0.3 * torch.sin(2 * np.pi * frequency * x_rot)

        # Place in center of intersection
        y_start = center_y - bar_size // 2
        y_end = y_start + bar_size
        x_start = center_x - bar_size // 2
        x_end = x_start + bar_size

        scene[y_start:y_end, x_start:x_end] = grating

        return scene