# HMM volatility states → Context bias y(t) → Stimulus z(t) → Observations x(t,k)
# HMM
import numpy as np
class HMMVolatilityController:
    def __init__(self):
        # HMM states represent different volatility regimes
        self.volatility_states = {
            'stable': {'hazard_rate': 0.001, 'tau_drift': 50},
            'moderate': {'hazard_rate': 0.005, 'tau_drift': 30},
            'volatile': {'hazard_rate': 0.02, 'tau_drift': 10}
        }
        # HMM transition matrix between volatility regimes
        self.transition_matrix = np.array([
            [0.95, 0.04, 0.01],  # stable -> {stable, moderate, volatile}
            [0.05, 0.90, 0.05],  # moderate -> ...
            [0.10, 0.20, 0.70]   # volatile -> ...
        ])
        self.current_volatility_state = 0  # Start in 'stable'

# Fixed volatility parameters
# hazard_rate = 0.005  # Constant
# tau_drift = 30       # Constant
def update_hierarchical_volatility(self):
    # Level 1: HMM volatility regime transitions
    if np.random.random() < self.volatility_transition_prob:
        self.current_volatility_state = self.sample_next_volatility_state()

    # Level 2: Context bias changes (your existing framework)
    current_params = self.volatility_states[self.current_volatility_state]
    hazard_rate = current_params['hazard_rate']
    tau_drift = current_params['tau_drift']

    # Your existing volatility controller with dynamic parameters
    if np.random.random() < hazard_rate:
        self.target_bias = np.random.choice([0.2, 0.8])

    alpha = 1.0 / tau_drift
    self.current_bias += alpha * (self.target_bias - self.current_bias)
