class DigitalPerceptualDiscrimination:
    def __init__(self):
        self.volatility_controller = VolatilityController(
            hazard_rate=0.005,  # From your tau parameters
            tau_drift=30        # Your context switching dynamics
        )
        self.bayesian_learner = RecursiveBayesianLearner()

    def process_trial(self, oriented_grating, context_bias):
        # Your exact framework: y(t) → z(t) → x(t,k) → R(t)
        surprise = self.bayesian_learner.compute_surprise(...)
        return surprise, action, confidence