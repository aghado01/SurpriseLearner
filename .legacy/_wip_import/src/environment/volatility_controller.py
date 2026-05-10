# src/environment/volatility_controller.py
import numpy as np
from typing import Tuple

class VolatilityController:
    """Controls time-varying directional bias with smooth transitions"""

    def __init__(self, hazard_rate: float = 0.005, tau_drift: float = 30,
                 bias_extremes: Tuple[float, float] = (0.2, 0.8)):
        self.hazard_rate = hazard_rate
        self.tau_drift = tau_drift
        self.bias_extremes = bias_extremes

        # Initialize at neutral
        self.current_bias = 0.5
        self.target_bias = 0.5
        self.history = []

    def update_step(self) -> float:
        """Update bias for one time step"""
        # Occasional target switches (unpredictable timing)
        if np.random.random() < self.hazard_rate:
            self.target_bias = np.random.choice(self.bias_extremes)

        # Continuous drift toward target (smooth, gradual)
        alpha = 1.0 / self.tau_drift
        self.current_bias += alpha * (self.target_bias - self.current_bias)

        # Store history for analysis
        self.history.append({
            'current_bias': self.current_bias,
            'target_bias': self.target_bias
        })

        return self.current_bias

    def get_current_bias(self) -> float:
        """Get current P(left cue)"""
        return self.current_bias