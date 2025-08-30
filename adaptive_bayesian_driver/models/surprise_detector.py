import numpy as np
from typing import List, Dict

class SurpriseDetector:
    """
    LC-NE inspired surprise detection from reconstruction errors.

    Implements:
    - Phasic NE: Sudden deviations from baseline
    - Tonic NE: Overall uncertainty level
    - Adaptive baseline tracking
    """

    def __init__(self, baseline_window: int = 20):
        self.baseline_window = baseline_window
        self.baseline_error = None
        self.surprise_history = []

    def compute_surprise(self, current_error: float,
                        error_history: List[float]) -> float:
        """Compute surprise signal from reconstruction error"""

        if len(error_history) < 5:
            self.surprise_history.append(0.0)
            return 0.0

        # Update adaptive baseline
        recent_errors = error_history[-self.baseline_window:]
        self.baseline_error = np.mean(recent_errors)

        # Compute surprise as deviation from baseline
        if self.baseline_error > 0:
            surprise = (current_error - self.baseline_error) / self.baseline_error
        else:
            surprise = 0.0

        # Clip to reasonable range
        surprise = np.clip(surprise, -2.0, 2.0)
        self.surprise_history.append(surprise)

        return surprise

    def get_phasic_ne_signal(self, surprise: float) -> float:
        """Generate phasic NE signal (positive surprise only)"""
        return max(0, surprise)

    def get_tonic_ne_signal(self, context_uncertainty: float) -> float:
        """Generate tonic NE signal from context uncertainty"""
        return context_uncertainty

    def get_surprise_statistics(self) -> Dict:
        """Get surprise detection statistics"""
        if len(self.surprise_history) < 10:
            return {'mean_surprise': 0, 'surprise_variance': 0}

        return {
            'mean_surprise': np.mean(self.surprise_history),
            'surprise_variance': np.var(self.surprise_history),
            'recent_surprise_rate': np.mean([abs(s) > 0.5 for s in
                                           self.surprise_history[-20:]])
        }
