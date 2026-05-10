# Bias context (time-varying with volatility)
current_left_bias = 0.7  # 70% left cues, 30% right cues

# Danger probability (fixed)
danger_probability = 0.8  # 80% danger, 20% no danger

# These combine factorially to create 4 trial types:
trial_probabilities = {
    'danger_left': 0.8 * 0.7 = 0.56,    # Most common in left-bias context
    'danger_right': 0.8 * 0.3 = 0.24,   # Less common but still substantial
    'safe_left': 0.2 * 0.7 = 0.14,      # Rare but follows bias
    'safe_right': 0.2 * 0.3 = 0.06      # Rarest combination
}