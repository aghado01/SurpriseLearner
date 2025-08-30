def emergent_bias_detection(self, stimulus_sequence):
    reconstruction_errors = []

    for stimulus in stimulus_sequence:
        # Generator tries to reconstruct based on current priors
        z_optimal = self.optimize_latent(stimulus)
        reconstruction = self.generator(z_optimal)
        error = ||stimulus - reconstruction||²

        # Patterns in error reveal statistical structure
        reconstruction_errors.append(error)

    # Bias emerges from error patterns, not explicit tracking
    return self.detect_patterns_in_errors(reconstruction_errors)
