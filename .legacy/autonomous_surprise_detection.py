class AutonomousSurpriseDetection:
    def __init__(self):
        # NO pre-defined surprise labels
        self.reconstruction_history = []
        self.expectation_violations = []

    def compute_intrinsic_surprise(self, observation, reconstruction):
        # System measures its own prediction error
        current_error = ||observation - reconstruction||²

        # Surprise = deviation from system's own learned baseline
        baseline = self.estimate_own_baseline()
        surprise = (current_error - baseline) / baseline

        return surprise  # Emerges from system's experience
