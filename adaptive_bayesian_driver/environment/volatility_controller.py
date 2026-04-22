"""
Volatility controller for managing environmental changes.

Controls the time-varying bias in the environment with smooth transitions
and context switches.
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)

class VolatilityRegime(Enum):
    """Types of volatility regimes."""
    STABLE = "stable"
    TRANSITIONING = "transitioning"
    VOLATILE = "volatile"

class VolatilityController:
    """
    Controls environmental volatility with smooth transitions.
    
    Implements a drift-diffusion process with occasional context switches,
    following the LC-NE framework for environmental adaptation.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize volatility controller.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # Volatility parameters
        self.hazard_rate = config['volatility_parameters']['hazard_rate']
        self.tau_drift = config['volatility_parameters']['tau_drift']
        self.bias_extremes = config['volatility_parameters']['bias_extremes']
        
        # Current state
        self.current_bias = 0.5  # Start at neutral
        self.target_bias = 0.5
        self.volatility_regime = VolatilityRegime.STABLE
        
        # History tracking
        self.bias_history = []
        self.regime_history = []
        self.context_switches = []
        
        # Adaptive parameters
        self.adaptive_hazard_rate = self.hazard_rate
        self.surprise_memory = []
        
        logger.info(f"Initialized VolatilityController with hazard_rate={self.hazard_rate}")
    
    def update(self, step: int, surprise_signal: Optional[float] = None) -> Dict:
        """
        Update volatility state for current step.
        
        Args:
            step: Current simulation step
            surprise_signal: Optional surprise signal to adapt volatility
            
        Returns:
            Current volatility state
        """
        # Store surprise signal for adaptation
        if surprise_signal is not None:
            self.surprise_memory.append(surprise_signal)
            if len(self.surprise_memory) > 50:  # Keep last 50 signals
                self.surprise_memory.pop(0)
        
        # Adapt hazard rate based on recent surprise
        self._adapt_hazard_rate()
        
        # Check for context switch
        context_switched = False
        if np.random.rand() < self.adaptive_hazard_rate:
            self._switch_context()
            context_switched = True
        
        # Drift toward target bias
        self._drift_toward_target()
        
        # Update volatility regime
        self._update_volatility_regime()
        
        # Store history
        self.bias_history.append(self.current_bias)
        self.regime_history.append(self.volatility_regime)
        
        if context_switched:
            self.context_switches.append(step)
        
        return {
            'current_bias': self.current_bias,
            'target_bias': self.target_bias,
            'volatility_regime': self.volatility_regime.value,
            'context_switched': context_switched,
            'adaptive_hazard_rate': self.adaptive_hazard_rate,
            'drift_rate': self._compute_drift_rate()
        }
    
    def _adapt_hazard_rate(self):
        """Adapt hazard rate based on recent surprise signals."""
        if len(self.surprise_memory) < 10:
            return
        
        # High surprise increases hazard rate (more likely to switch)
        recent_surprise = np.mean(self.surprise_memory[-10:])
        
        # Adaptive factor based on surprise
        if recent_surprise > 0.7:
            adaptation_factor = 1.5
        elif recent_surprise > 0.3:
            adaptation_factor = 1.0
        else:
            adaptation_factor = 0.8
        
        # Update hazard rate with bounds
        self.adaptive_hazard_rate = np.clip(
            self.hazard_rate * adaptation_factor,
            0.001,  # Minimum hazard rate
            0.05    # Maximum hazard rate
        )
    
    def _switch_context(self):
        """Switch to new context bias."""
        # Choose new target bias
        if self.target_bias < 0.5:
            self.target_bias = np.random.uniform(0.6, self.bias_extremes[1])
        else:
            self.target_bias = np.random.uniform(self.bias_extremes[0], 0.4)
        
        # Set volatility regime
        self.volatility_regime = VolatilityRegime.TRANSITIONING
        
        logger.info(f"Context switch: target_bias={self.target_bias:.3f}")
    
    def _drift_toward_target(self):
        """Drift current bias toward target bias."""
        drift_rate = self._compute_drift_rate()
        
        # Drift with some noise
        drift = (self.target_bias - self.current_bias) * drift_rate
        noise = np.random.randn() * 0.02  # Small amount of noise
        
        self.current_bias += drift + noise
        
        # Keep within bounds
        self.current_bias = np.clip(self.current_bias, 0.0, 1.0)
    
    def _compute_drift_rate(self) -> float:
        """Compute current drift rate."""
        base_rate = 1.0 / self.tau_drift
        
        # Faster drift during transitions
        if self.volatility_regime == VolatilityRegime.TRANSITIONING:
            return base_rate * 2.0
        elif self.volatility_regime == VolatilityRegime.VOLATILE:
            return base_rate * 1.5
        else:
            return base_rate
    
    def _update_volatility_regime(self):
        """Update volatility regime based on current state."""
        # Distance from target
        distance_to_target = abs(self.current_bias - self.target_bias)
        
        # Recent volatility
        if len(self.bias_history) >= 10:
            recent_volatility = np.std(self.bias_history[-10:])
        else:
            recent_volatility = 0.0
        
        # Determine regime
        if distance_to_target < 0.05 and recent_volatility < 0.02:
            self.volatility_regime = VolatilityRegime.STABLE
        elif distance_to_target > 0.2 or recent_volatility > 0.05:
            self.volatility_regime = VolatilityRegime.VOLATILE
        else:
            self.volatility_regime = VolatilityRegime.TRANSITIONING
    
    def get_current_bias(self) -> float:
        """Get current directional bias."""
        return self.current_bias
    
    def get_volatility_regime(self) -> VolatilityRegime:
        """Get current volatility regime."""
        return self.volatility_regime
    
    def get_statistics(self) -> Dict:
        """Get statistics about volatility behavior."""
        if len(self.bias_history) < 2:
            return {
                'mean_bias': 0.5,
                'bias_std': 0.0,
                'n_context_switches': 0,
                'time_in_regimes': {}
            }
        
        # Compute basic statistics
        mean_bias = np.mean(self.bias_history)
        bias_std = np.std(self.bias_history)
        n_context_switches = len(self.context_switches)
        
        # Time in each regime
        regime_counts = {}
        for regime in self.regime_history:
            regime_counts[regime.value] = regime_counts.get(regime.value, 0) + 1
        
        total_steps = len(self.regime_history)
        time_in_regimes = {k: v/total_steps for k, v in regime_counts.items()}
        
        return {
            'mean_bias': mean_bias,
            'bias_std': bias_std,
            'n_context_switches': n_context_switches,
            'time_in_regimes': time_in_regimes,
            'current_regime': self.volatility_regime.value,
            'recent_surprise': np.mean(self.surprise_memory[-10:]) if self.surprise_memory else 0.0
        }
    
    def reset(self):
        """Reset volatility controller state."""
        self.current_bias = 0.5
        self.target_bias = 0.5
        self.volatility_regime = VolatilityRegime.STABLE
        self.adaptive_hazard_rate = self.hazard_rate
        
        # Clear history
        self.bias_history.clear()
        self.regime_history.clear()
        self.context_switches.clear()
        self.surprise_memory.clear()
        
        logger.info("Reset VolatilityController")

class HMMVolatilityController(VolatilityController):
    """
    HMM-based volatility controller for more complex state dynamics.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # HMM parameters
        self.n_hidden_states = config.get('n_hidden_states', 3)
        self.current_hidden_state = 0
        
        # Transition matrix (states x states)
        self.transition_matrix = self._initialize_transition_matrix()
        
        # Emission parameters (hidden state -> bias parameters)
        self.emission_params = self._initialize_emission_params()
        
        logger.info(f"Initialized HMMVolatilityController with {self.n_hidden_states} hidden states")
    
    def _initialize_transition_matrix(self) -> np.ndarray:
        """Initialize HMM transition matrix."""
        # Create transition matrix with self-transitions and occasional switches
        transition_matrix = np.zeros((self.n_hidden_states, self.n_hidden_states))
        
        for i in range(self.n_hidden_states):
            # High probability of staying in same state
            transition_matrix[i, i] = 1.0 - self.hazard_rate * (self.n_hidden_states - 1)
            
            # Equal probability of transitioning to other states
            for j in range(self.n_hidden_states):
                if i != j:
                    transition_matrix[i, j] = self.hazard_rate
        
        return transition_matrix
    
    def _initialize_emission_params(self) -> Dict:
        """Initialize emission parameters for each hidden state."""
        # Each hidden state has different bias characteristics
        params = {}
        
        for i in range(self.n_hidden_states):
            # Distribute bias targets across extremes
            if i == 0:
                # Low bias state
                params[i] = {'mean': self.bias_extremes[0], 'std': 0.05}
            elif i == self.n_hidden_states - 1:
                # High bias state
                params[i] = {'mean': self.bias_extremes[1], 'std': 0.05}
            else:
                # Intermediate states
                bias_range = self.bias_extremes[1] - self.bias_extremes[0]
                mean_bias = self.bias_extremes[0] + (i / (self.n_hidden_states - 1)) * bias_range
                params[i] = {'mean': mean_bias, 'std': 0.1}
        
        return params
    
    def update(self, step: int, surprise_signal: Optional[float] = None) -> Dict:
        """Update HMM volatility state."""
        # Update hidden state
        self._update_hidden_state()
        
        # Generate bias from current hidden state
        state_params = self.emission_params[self.current_hidden_state]
        self.target_bias = np.random.normal(state_params['mean'], state_params['std'])
        self.target_bias = np.clip(self.target_bias, 0.0, 1.0)
        
        # Update current bias (faster convergence)
        self.current_bias = 0.7 * self.current_bias + 0.3 * self.target_bias
        
        # Determine volatility regime based on hidden state
        self._update_volatility_regime_hmm()
        
        # Store history
        self.bias_history.append(self.current_bias)
        self.regime_history.append(self.volatility_regime)
        
        return {
            'current_bias': self.current_bias,
            'target_bias': self.target_bias,
            'hidden_state': self.current_hidden_state,
            'volatility_regime': self.volatility_regime.value,
            'transition_prob': self.transition_matrix[self.current_hidden_state, :].tolist()
        }
    
    def _update_hidden_state(self):
        """Update hidden state based on transition probabilities."""
        # Sample next state
        probs = self.transition_matrix[self.current_hidden_state, :]
        self.current_hidden_state = np.random.choice(self.n_hidden_states, p=probs)
    
    def _update_volatility_regime_hmm(self):
        """Update volatility regime based on hidden state."""
        # Map hidden states to volatility regimes
        if self.current_hidden_state in [0, self.n_hidden_states - 1]:
            # Extreme states are more stable
            self.volatility_regime = VolatilityRegime.STABLE
        else:
            # Intermediate states are more volatile
            self.volatility_regime = VolatilityRegime.VOLATILE
