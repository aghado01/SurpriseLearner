#!/usr/bin/env python3
"""
Demo script for adaptive-bayesian-driver package.
Tests basic functionality and package import.
"""

import os
import sys

# Add current directory to Python path for development
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import src

    print("✓ Package import successful")
    print(f"✓ Version: {src.__version__}")
    print(f"✓ Author: {src.__author__}")
    print(f"✓ CUDA Available: {src.CUDA_AVAILABLE}")
    print(f"✓ Device: {src.DEVICE}")

    # Test device utility
    from src.utils.device import get_device, get_device_info

    device = get_device()
    print(f"✓ Device utility: {device}")
    print(f"✓ Device info: {get_device_info()}")

    print("\n🎉 Demo completed successfully!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
