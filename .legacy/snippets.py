# Easy left cue during right epoch: Clear mismatch
reconstruction_error_easy = ||actual_left - expected_right||² # HIGH

# Difficult left cue during right epoch: Ambiguous perception
reconstruction_error_difficult = ||ambiguous_left - expected_right||² # LOWER


# Danger + left cue during left bias epoch
context_expectation = "left_bias" 
stimulus = "danger_left"
action = "turn_right"  # Expected avoidance
surprise_level = "baseline"


# Danger + right cue during left bias epoch  
context_expectation = "left_bias"
stimulus = "danger_right" 
action = "turn_left"   # Unexpected avoidance direction
surprise_level = "moderate" # Violates bias but not danger model

# White background during any context
context_expectation = "any_bias"
stimulus = "white_background"
action = "follow_cue"  # No rule override needed
surprise_level = "high"  # Violates danger expectation entirely


# High surprise, correct response
context_belief = "80% left bias expected"
actual_stimulus = "right cue" 
monkey_response = "correct right turn"
surprise_level = "HIGH" # Violated context expectation despite correct behavior

# Low surprise, incorrect response  
context_belief = "80% left bias expected"
actual_stimulus = "left cue"
monkey_response = "incorrect right turn" 
surprise_level = "LOW" # Matched context expectation despite wrong choice


# Each trial provides binary feedback
feedback_signal = correct_choice  # 1 or 0
prediction_error = ||expected_outcome - actual_feedback||²
surprise_total = perceptual_surprise + outcome_surprise

# No pre-defined bias detector needed
# Bias tracking emerges from optimization:
minimize(surprise_perceptual + surprise_outcome)
→ learns to estimate P(left|context) automatically
→ adaptive decision boundaries emerge naturally


# You control the grating generation, so you know the true orientation
true_orientation = generate_oriented_grating(angle=45)  # Left-pointing
system_choice = classify_orientation(true_orientation)   # System says "right"
feedback = (system_choice == "left")  # 0 = wrong, 1 = correct
