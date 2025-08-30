import numpy as np

def generate_bias_sequence(self, n_trials=1000):
    bias_history = []

    for trial in range(n_trials):
        self.update_step()  # Update bias state
        bias_history.append(self.current_bias)

    return np.array(bias_history)

# Visualize to verify smoothness
# import matplotlib.pyplot as plt
# env = VolatilityController(hazard_rate=0.005, tau_drift=30)
# bias_history = env.generate_bias_sequence(n_trials=1000)
# plt.plot(bias_history)
# plt.ylabel('P(left turn)')
# plt.xlabel('Trial number')
# plt.title('Bias evolution with τ=30, hazard=0.005')
