#!/usr/bin/env python3
"""Debug script to test the actual shapes returned by SceneRenderer."""

import sys
import os
sys.path.insert(0, os.path.abspath('.'))

from adaptive_bayesian_driver.environment import SceneRenderer

def test_scene_renderer():
    print("Testing SceneRenderer...")

    # Create config
    config = {
        'visual_parameters': {
            'scene_size': [64, 64],
            'safe_background_color': [0, 255, 0],
            'danger_background_color': [255, 0, 0]
        }
    }

    renderer = SceneRenderer(config)

    # Test parameters
    params = {
        'has_danger': True,
        'orientation_angle': 45.0,
        'difficulty': 0.2,
        'correct_direction': 'right'
    }

    scene, metadata = renderer.render_scene(params)

    print(f"Scene shape: {scene.shape}")
    print(f"Scene type: {type(scene)}")
    print(f"Expected shape: (1, 64, 64, 3)")
    print(f"Shapes match: {scene.shape == (1, 64, 64, 3)}")

if __name__ == "__main__":
    test_scene_renderer()
