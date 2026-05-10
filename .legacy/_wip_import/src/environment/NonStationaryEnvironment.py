class NonStationaryEnvironment:
    def __init__(self):
        # Fast timescale: Bias volatility (your existing framework)
        self.bias_hazard_rate = 0.005  # Context switches
        self.bias_tau = 30             # Drift time constant

        # Medium timescale: Rule volatility
        self.rule_change_rate = 0.001  # Danger sign rules occasionally flip
        self.danger_prob_drift = 0.02  # 80% danger slowly varies ±10%

        # Slow timescale: Stimulus statistics
        self.stimulus_drift_rate = 0.0005  # Difficulty mappings slowly shift

    def update_all_timescales(self):
        self.update_bias_context()      # Fast: Left/right bias
        self.update_danger_rules()      # Medium: Override rules
        self.update_stimulus_stats()    # Slow: Perceptual mappings