import numpy as np

class TimeVaryingContextEnvironment:
    def __init__(self):
        self.current_left_prob = 0.5  # Current P(left direction)
        self.target_left_prob = 0.5   # Target bias
        self.tau_volatility = 50      # Time constant for bias evolution
        self.hazard_rate = 0.02       # P(bias target change per trial)

        # Fixed danger probability
        self.danger_prob = 0.8        # 80% danger, 20% control

    def generate_trial(self):
        # Update context bias (your y(t) dynamics)
        if np.random.random() < self.hazard_rate:
            self.target_left_prob = np.random.choice([0.2, 0.8])

        # Evolve toward target bias
        alpha = 1.0 / self.tau_volatility
        self.current_left_prob += alpha * (self.target_left_prob - self.current_left_prob)

        # Generate trial components
        left_direction = np.random.random() < self.current_left_prob
        danger_present = np.random.random() < self.danger_prob
        difficulty = np.random.choice([0, 1, 2])  # Easy/moderate/hard

        return left_direction, danger_present, difficulty
