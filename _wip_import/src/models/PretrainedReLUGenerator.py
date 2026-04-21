class PretrainedReLUGenerator:
    def __init__(self):
        # Start with basic oriented grating patterns
        self.W1, self.W2 = self.load_pretrained_weights()
        # Or even simpler: hand-craft basic grating generation

    def generate_pattern(self, orientation, difficulty):
        # Simple parametric generation of oriented gratings
        # No learning required - just functional from day 1