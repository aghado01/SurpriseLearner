class SurpriseDetector:
    def __init__(self, baseline_window: int = 20):
        self.baseline_window = baseline_window
        self.baseline_error = None
        self.surprise_history = []

    def adaptive_surprise_threshold(self, current_uncertainty: float,
                                  prediction_confidence: float,
                                  volatility_state: str) -> float:
        """
        Compute adaptive surprise threshold based on current epistemic state

        Args:
            current_uncertainty: Context uncertainty from bayesian_learner
            prediction_confidence: Recent prediction accuracy
            volatility_state: Current environmental volatility level
        """
        base_threshold = 0.5

        # Higher uncertainty → lower threshold (more sensitive)
        uncertainty_modulation = 1.0 - current_uncertainty

        # Poor prediction accuracy → lower threshold
        confidence_modulation = 1.0 - prediction_confidence

        # Volatile environments → lower threshold
        volatility_modulation = self.get_volatility_factor(volatility_state)

        adaptive_threshold = (base_threshold *
                            uncertainty_modulation *
                            confidence_modulation *
                            volatility_modulation)

        return np.clip(adaptive_threshold, 0.1, 0.9)

    def compute_surprise(self, current_error: float,
                        error_history: List[float],
                        context_uncertainty: float = None,
                        prediction_confidence: float = None) -> float:
        """Enhanced surprise computation with adaptive thresholds"""

        # Compute base surprise
        surprise = self._compute_base_surprise(current_error, error_history)

        # Apply adaptive threshold if context info available
        if context_uncertainty is not None and prediction_confidence is not None:
            threshold = self.adaptive_surprise_threshold(
                context_uncertainty, prediction_confidence, "moderate"
            )
            # Modulate surprise based on adaptive threshold
            surprise = surprise / threshold

        return surprise