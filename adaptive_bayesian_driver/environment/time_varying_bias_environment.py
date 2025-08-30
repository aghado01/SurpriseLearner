import numpy as np

class TimeVaryingBiasEnvironment:
    def __init__(self):
        self.current_bias = 0.5  # initialize as unbiased
        self.target_bias = 0.5   # Current target bias
        self.tau_volatility = 50  # Time constant for bias evolution
        self.hazard_rate = 0.02  # Probability of bias target change per trial

    def update_bias_target(self):
        # Hazard-based target switching
        if np.random.random() < self.hazard_rate:
            # Sample new target: 0.2 (80% left) to 0.8 (80% right)
            self.target_bias = np.random.choice([0.2, 0.8])

    def evolve_bias(self):
        # Gradual drift toward target with time constant
        alpha = 1.0 / self.tau_volatility
        self.current_bias += alpha * (self.target_bias - self.current_bias)

    def generate_trial(self):
        self.update_bias_target()
        self.evolve_bias()
        # Generate left/right cue based on current bias
        return np.random.random() < self.current_bias
