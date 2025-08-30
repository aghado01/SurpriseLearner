"""
Scene renderer for generating driving scenarios.

Creates simple 64x64 fork intersection scenes with oriented bars and danger signs.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class SceneRenderer:
    """
    Renders driving scenes with fork intersections and oriented bars.
    
    Creates simple sprite-based scenes for testing adaptive learning algorithms.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize scene renderer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.scene_size = config['visual_parameters']['scene_size']
        self.safe_color = config['visual_parameters']['safe_background_color']
        self.danger_color = config['visual_parameters']['danger_background_color']
        
        # Scene parameters
        self.bar_width = 4
        self.bar_length = 20
        self.intersection_width = 8
        
        logger.info(f"Initialized SceneRenderer with scene_size={self.scene_size}")
    
    def render_scene(self, scene_params: Dict) -> Tuple[np.ndarray, Dict]:
        """
        Render a single scene based on parameters.
        
        Args:
            scene_params: Dictionary containing scene parameters
            
        Returns:
            Tuple of (rendered_scene, metadata)
        """
        # Extract parameters
        has_danger = scene_params.get('has_danger', False)
        orientation_angle = scene_params.get('orientation_angle', 0)
        difficulty = scene_params.get('difficulty', 0.0)
        correct_direction = scene_params.get('correct_direction', 'right')
        
        # Create base scene
        scene = self._create_base_scene(has_danger)
        
        # Add fork intersection
        scene = self._add_fork_intersection(scene)
        
        # Add oriented bar
        scene = self._add_oriented_bar(scene, orientation_angle)
        
        # Add difficulty (noise, occlusion)
        if difficulty > 0:
            scene = self._add_difficulty(scene, difficulty)
        
        # Convert to tensor
        scene_tensor = torch.tensor(scene, dtype=torch.float32).unsqueeze(0)
        
        # Normalize to [0, 1]
        scene_tensor = scene_tensor / 255.0
        
        # Metadata
        metadata = {
            'has_danger': has_danger,
            'orientation_angle': orientation_angle,
            'difficulty': difficulty,
            'correct_direction': correct_direction,
            'scene_size': self.scene_size
        }
        
        return scene_tensor, metadata
    
    def _create_base_scene(self, has_danger: bool) -> np.ndarray:
        """Create base scene with background color."""
        scene = np.zeros((self.scene_size[0], self.scene_size[1], 3), dtype=np.uint8)
        
        if has_danger:
            # Yellow background for danger
            scene[:, :] = self.danger_color
        else:
            # Gray background for safe
            scene[:, :] = self.safe_color
        
        return scene
    
    def _add_fork_intersection(self, scene: np.ndarray) -> np.ndarray:
        """Add fork intersection to scene."""
        h, w = scene.shape[:2]
        center_x, center_y = w // 2, h // 2
        
        # Main road (vertical)
        road_width = self.intersection_width
        x_start = center_x - road_width // 2
        x_end = center_x + road_width // 2
        
        # Darker color for roads
        road_color = [30, 30, 30]
        scene[center_y - h//4:center_y + h//4, x_start:x_end] = road_color
        
        # Fork branches (diagonal)
        branch_length = h // 4
        branch_width = road_width // 2
        
        # Left branch
        for i in range(branch_length):
            y = center_y + i
            x_left = center_x - i // 2
            x_right = x_left + branch_width
            if 0 <= y < h and 0 <= x_left < w and 0 <= x_right < w:
                scene[y, x_left:x_right] = road_color
        
        # Right branch
        for i in range(branch_length):
            y = center_y + i
            x_left = center_x + i // 2
            x_right = x_left + branch_width
            if 0 <= y < h and 0 <= x_left < w and 0 <= x_right < w:
                scene[y, x_left:x_right] = road_color
        
        return scene
    
    def _add_oriented_bar(self, scene: np.ndarray, angle: float) -> np.ndarray:
        """Add oriented bar indicating direction."""
        h, w = scene.shape[:2]
        center_x, center_y = w // 2, h // 2 - 10  # Slightly above center
        
        # Create oriented bar
        bar_color = [255, 255, 255]  # White bar
        
        # Simple line based on angle
        if -45 <= angle <= 45:  # Horizontal-ish
            # Horizontal bar
            x_start = center_x - self.bar_length // 2
            x_end = center_x + self.bar_length // 2
            y_start = center_y - self.bar_width // 2
            y_end = center_y + self.bar_width // 2
            
            scene[y_start:y_end, x_start:x_end] = bar_color
            
        elif angle > 45 or angle < -45:  # Vertical-ish
            # Vertical bar
            x_start = center_x - self.bar_width // 2
            x_end = center_x + self.bar_width // 2
            y_start = center_y - self.bar_length // 2
            y_end = center_y + self.bar_length // 2
            
            scene[y_start:y_end, x_start:x_end] = bar_color
        
        return scene
    
    def _add_difficulty(self, scene: np.ndarray, difficulty: float) -> np.ndarray:
        """Add difficulty through noise and occlusion."""
        # Add Gaussian noise
        noise_std = difficulty * 30  # Scale noise with difficulty
        noise = np.random.normal(0, noise_std, scene.shape).astype(np.int16)
        scene = scene.astype(np.int16) + noise
        scene = np.clip(scene, 0, 255).astype(np.uint8)
        
        # Add occlusion
        if difficulty > 0.5:
            occlusion_size = int(difficulty * 20)
            h, w = scene.shape[:2]
            
            # Random occlusion location
            top = np.random.randint(0, h - occlusion_size)
            left = np.random.randint(0, w - occlusion_size)
            
            # Black occlusion
            scene[top:top+occlusion_size, left:left+occlusion_size] = [0, 0, 0]
        
        return scene
    
    def render_scene_batch(self, scene_params_list: List[Dict]) -> Tuple[torch.Tensor, List[Dict]]:
        """
        Render a batch of scenes.
        
        Args:
            scene_params_list: List of scene parameter dictionaries
            
        Returns:
            Tuple of (batch_tensor, metadata_list)
        """
        scenes = []
        metadata_list = []
        
        for params in scene_params_list:
            scene, metadata = self.render_scene(params)
            scenes.append(scene)
            metadata_list.append(metadata)
        
        # Stack into batch
        batch_tensor = torch.stack(scenes, dim=0)
        
        return batch_tensor, metadata_list
    
    def create_scene_sequence(self, n_scenes: int, bias: float, 
                            danger_probability: float = 0.8) -> Tuple[torch.Tensor, List[Dict]]:
        """
        Create a sequence of scenes with specified bias.
        
        Args:
            n_scenes: Number of scenes to generate
            bias: Directional bias (0=left, 1=right)
            danger_probability: Probability of danger background
            
        Returns:
            Tuple of (scene_sequence, metadata_list)
        """
        scene_params_list = []
        
        for i in range(n_scenes):
            # Determine if scene has danger
            has_danger = np.random.random() < danger_probability
            
            # Determine correct direction based on bias
            if np.random.random() < bias:
                correct_direction = 'right'
                orientation_angle = np.random.uniform(-30, 30)  # Right-leaning
            else:
                correct_direction = 'left'
                orientation_angle = np.random.uniform(60, 120)  # Left-leaning
            
            # Random difficulty
            difficulty = np.random.uniform(0.0, 0.5)
            
            params = {
                'has_danger': has_danger,
                'orientation_angle': orientation_angle,
                'difficulty': difficulty,
                'correct_direction': correct_direction
            }
            
            scene_params_list.append(params)
        
        return self.render_scene_batch(scene_params_list)
    
    def visualize_scene(self, scene_tensor: torch.Tensor, save_path: str = None) -> np.ndarray:
        """
        Visualize a scene tensor.
        
        Args:
            scene_tensor: Scene tensor to visualize
            save_path: Optional path to save image
            
        Returns:
            Scene as numpy array
        """
        # Convert tensor to numpy
        if scene_tensor.dim() == 4:
            scene_tensor = scene_tensor[0]  # Take first in batch
        
        scene_np = scene_tensor.squeeze().numpy()
        
        # Convert to uint8
        scene_np = (scene_np * 255).astype(np.uint8)
        
        # Convert to PIL Image if needed
        if save_path:
            if scene_np.ndim == 3:
                image = Image.fromarray(scene_np)
            else:
                image = Image.fromarray(scene_np, mode='L')
            image.save(save_path)
        
        return scene_np

class MNISTSceneRenderer:
    """
    MNIST-based scene renderer for initial testing.
    """
    
    def __init__(self, config: Dict):
        """Initialize MNIST scene renderer."""
        self.config = config
        self.scene_size = config['visual_parameters']['scene_size']
        
        # Try to load MNIST data
        try:
            from torchvision import datasets, transforms
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            
            # Load MNIST dataset
            self.dataset = datasets.MNIST(
                root='./data', 
                train=True, 
                download=True, 
                transform=self.transform
            )
            
            # Separate low and high digits
            self.low_indices = [i for i, (_, label) in enumerate(self.dataset) 
                              if label < 5]
            self.high_indices = [i for i, (_, label) in enumerate(self.dataset) 
                               if label >= 5]
            
            logger.info("Loaded MNIST dataset for scene rendering")
            
        except Exception as e:
            logger.warning(f"Could not load MNIST: {e}")
            self.dataset = None
    
    def render_mnist_scene(self, scene_params: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        Render MNIST-based scene.
        
        Args:
            scene_params: Scene parameters
            
        Returns:
            Tuple of (scene_tensor, metadata)
        """
        if self.dataset is None:
            # Fallback to dummy scene
            scene = torch.zeros(1, self.scene_size[0], self.scene_size[1])
            metadata = {'is_high': False, 'digit': 0}
            return scene, metadata
        
        # Get parameters
        bias = scene_params.get('bias', 0.5)
        difficulty = scene_params.get('difficulty', 0.0)
        
        # Select high or low digit based on bias
        if np.random.random() < bias:
            idx = np.random.choice(self.high_indices)
            is_high = True
        else:
            idx = np.random.choice(self.low_indices)
            is_high = False
        
        # Get image and label
        image, label = self.dataset[idx]
        
        # Add difficulty
        if difficulty > 0:
            image = self._add_mnist_difficulty(image, difficulty)
        
        # Resize to target size if needed
        if image.shape[-1] != self.scene_size[0]:
            import torch.nn.functional as F
            image = F.interpolate(
                image.unsqueeze(0), 
                size=self.scene_size, 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
        
        metadata = {
            'is_high': is_high,
            'digit': int(label),
            'difficulty': difficulty
        }
        
        return image, metadata
    
    def _add_mnist_difficulty(self, image: torch.Tensor, difficulty: float) -> torch.Tensor:
        """Add difficulty to MNIST image."""
        # Add noise
        noise = torch.randn_like(image) * difficulty * 0.5
        image = image + noise
        
        # Add occlusion
        if difficulty > 0.5:
            occlusion_size = int(difficulty * 10)
            h, w = image.shape[-2:]
            
            top = np.random.randint(0, h - occlusion_size)
            left = np.random.randint(0, w - occlusion_size)
            
            image[..., top:top+occlusion_size, left:left+occlusion_size] = 0
        
        return torch.clamp(image, 0, 1)
    
    def create_mnist_sequence(self, n_scenes: int, bias: float) -> Tuple[torch.Tensor, List[Dict]]:
        """Create sequence of MNIST scenes."""
        scenes = []
        metadata_list = []
        
        for i in range(n_scenes):
            difficulty = np.random.uniform(0.0, 0.3)
            params = {'bias': bias, 'difficulty': difficulty}
            
            scene, metadata = self.render_mnist_scene(params)
            scenes.append(scene)
            metadata_list.append(metadata)
        
        # Stack into batch
        batch_tensor = torch.stack(scenes, dim=0)
        
        return batch_tensor, metadata_list
