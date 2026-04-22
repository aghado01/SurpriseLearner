"""
Task HMM for modeling hidden state dynamics in the driving task.

Implements a Hidden Markov Model for task structure discovery and context tracking.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from enum import Enum
import logging
from scipy.stats import multivariate_normal

logger = logging.getLogger(__name__)

class TaskState(Enum):
    """Task states for the driving scenario."""
    SAFE_STRAIGHT = "safe_straight"
    SAFE_LEFT = "safe_left"
    SAFE_RIGHT = "safe_right"
    DANGER_AVOID_LEFT = "danger_avoid_left"
    DANGER_AVOID_RIGHT = "danger_avoid_right"

class TaskHMM:
    """
    Hidden Markov Model for task structure discovery.
    
    Models the hidden states of the driving task and their transitions.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize Task HMM.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.n_states = len(TaskState)
        self.state_names = [state.value for state in TaskState]
        
        # Initialize HMM parameters
        self.transition_matrix = self._initialize_transition_matrix()
        self.emission_params = self._initialize_emission_params()
        self.initial_state_probs = self._initialize_initial_state_probs()
        
        # Current state tracking
        self.current_state = 0
        self.state_history = []
        self.observation_history = []
        
        # Learning parameters
        self.learning_rate = config.get('hmm_learning_rate', 0.01)
        self.adaptation_enabled = config.get('hmm_adaptation', True)
        
        logger.info(f"Initialized TaskHMM with {self.n_states} states")
    
    def _initialize_transition_matrix(self) -> np.ndarray:
        """Initialize transition matrix with task-specific structure."""
        # Create transition matrix with task logic
        A = np.zeros((self.n_states, self.n_states))
        
        # Define transition probabilities based on task structure
        # High probability of staying in same state
        for i in range(self.n_states):
            A[i, i] = 0.8
        
        # Specific transition patterns
        # Safe states can transition to any state
        for i in range(3):  # Safe states
            remaining_prob = 1.0 - A[i, i]
            for j in range(self.n_states):
                if i != j:
                    A[i, j] = remaining_prob / (self.n_states - 1)
        
        # Danger states prefer to stay or go to safe states
        for i in range(3, self.n_states):  # Danger states
            remaining_prob = 1.0 - A[i, i]
            # Higher probability to safe states
            for j in range(3):
                A[i, j] = remaining_prob * 0.4 / 3
            # Lower probability to other danger states
            for j in range(3, self.n_states):
                if i != j:
                    A[i, j] = remaining_prob * 0.2 / (self.n_states - 4)
        
        return A
    
    def _initialize_emission_params(self) -> Dict:
        """Initialize emission parameters for each state."""
        params = {}
        
        # Each state has different observation characteristics
        for i, state in enumerate(TaskState):
            if state == TaskState.SAFE_STRAIGHT:
                params[i] = {
                    'background_danger_prob': 0.2,
                    'orientation_mean': 0.0,
                    'orientation_std': 15.0,
                    'correct_direction': 'straight'
                }
            elif state == TaskState.SAFE_LEFT:
                params[i] = {
                    'background_danger_prob': 0.2,
                    'orientation_mean': 90.0,
                    'orientation_std': 20.0,
                    'correct_direction': 'left'
                }
            elif state == TaskState.SAFE_RIGHT:
                params[i] = {
                    'background_danger_prob': 0.2,
                    'orientation_mean': -90.0,
                    'orientation_std': 20.0,
                    'correct_direction': 'right'
                }
            elif state == TaskState.DANGER_AVOID_LEFT:
                params[i] = {
                    'background_danger_prob': 0.9,
                    'orientation_mean': 90.0,
                    'orientation_std': 25.0,
                    'correct_direction': 'left'  # Avoid by going left
                }
            elif state == TaskState.DANGER_AVOID_RIGHT:
                params[i] = {
                    'background_danger_prob': 0.9,
                    'orientation_mean': -90.0,
                    'orientation_std': 25.0,
                    'correct_direction': 'right'  # Avoid by going right
                }
        
        return params
    
    def _initialize_initial_state_probs(self) -> np.ndarray:
        """Initialize initial state probabilities."""
        # Start with uniform distribution
        return np.ones(self.n_states) / self.n_states
    
    def predict_next_state(self) -> np.ndarray:
        """Predict next state probabilities."""
        current_state_probs = np.zeros(self.n_states)
        current_state_probs[self.current_state] = 1.0
        
        next_state_probs = current_state_probs @ self.transition_matrix
        return next_state_probs
    
    def update_state(self, observation: Dict) -> Dict:
        """
        Update state based on observation.
        
        Args:
            observation: Dictionary containing observation features
            
        Returns:
            State update results
        """
        # Compute emission probabilities
        emission_probs = self._compute_emission_probabilities(observation)
        
        # Predict next state
        predicted_probs = self.predict_next_state()
        
        # Update state (Bayes rule)
        posterior_probs = predicted_probs * emission_probs
        posterior_probs = posterior_probs / (np.sum(posterior_probs) + 1e-10)
        
        # Select most likely state
        self.current_state = np.argmax(posterior_probs)
        
        # Store history
        self.state_history.append(self.current_state)
        self.observation_history.append(observation)
        
        # Adapt parameters if enabled
        if self.adaptation_enabled:
            self._adapt_parameters(observation, posterior_probs)
        
        return {
            'current_state': self.current_state,
            'state_name': self.state_names[self.current_state],
            'state_probabilities': posterior_probs,
            'emission_probabilities': emission_probs,
            'predicted_probabilities': predicted_probs
        }
    
    def _compute_emission_probabilities(self, observation: Dict) -> np.ndarray:
        """Compute emission probabilities for current observation."""
        probs = np.zeros(self.n_states)
        
        for state_idx, params in self.emission_params.items():
            prob = 1.0
            
            # Background danger probability
            if 'has_danger' in observation:
                danger_prob = params['background_danger_prob']
                if observation['has_danger']:
                    prob *= danger_prob
                else:
                    prob *= (1.0 - danger_prob)
            
            # Orientation likelihood
            if 'orientation_angle' in observation:
                angle = observation['orientation_angle']
                mean = params['orientation_mean']
                std = params['orientation_std']
                
                # Gaussian likelihood
                angle_prob = np.exp(-0.5 * ((angle - mean) / std) ** 2)
                prob *= angle_prob
            
            # Correct direction consistency
            if 'correct_direction' in observation:
                if observation['correct_direction'] == params['correct_direction']:
                    prob *= 1.0
                else:
                    prob *= 0.3  # Lower but non-zero probability
            
            probs[state_idx] = prob
        
        return probs
    
    def _adapt_parameters(self, observation: Dict, posterior_probs: np.ndarray):
        """Adapt HMM parameters based on observation."""
        # Simple online adaptation
        for state_idx in range(self.n_states):
            if posterior_probs[state_idx] > 0.1:  # Only adapt if state is likely
                params = self.emission_params[state_idx]
                
                # Adapt orientation parameters
                if 'orientation_angle' in observation:
                    angle = observation['orientation_angle']
                    current_mean = params['orientation_mean']
                    
                    # Update mean
                    new_mean = ((1 - self.learning_rate) * current_mean + 
                               self.learning_rate * angle)
                    params['orientation_mean'] = new_mean
                
                # Adapt danger probability
                if 'has_danger' in observation:
                    current_prob = params['background_danger_prob']
                    target_prob = 1.0 if observation['has_danger'] else 0.0
                    
                    new_prob = ((1 - self.learning_rate) * current_prob + 
                               self.learning_rate * target_prob)
                    params['background_danger_prob'] = np.clip(new_prob, 0.01, 0.99)
    
    def generate_observation(self, state: Optional[int] = None) -> Dict:
        """
        Generate observation from current or specified state.
        
        Args:
            state: State to generate from (uses current state if None)
            
        Returns:
            Generated observation
        """
        if state is None:
            state = self.current_state
        
        params = self.emission_params[state]
        
        # Generate background danger
        has_danger = np.random.random() < params['background_danger_prob']
        
        # Generate orientation
        orientation_angle = np.random.normal(
            params['orientation_mean'], 
            params['orientation_std']
        )
        
        # Get correct direction
        correct_direction = params['correct_direction']
        
        return {
            'has_danger': has_danger,
            'orientation_angle': orientation_angle,
            'correct_direction': correct_direction,
            'state': state,
            'state_name': self.state_names[state]
        }
    
    def compute_likelihood(self, observation_sequence: List[Dict]) -> float:
        """
        Compute likelihood of observation sequence.
        
        Args:
            observation_sequence: Sequence of observations
            
        Returns:
            Log-likelihood of sequence
        """
        if not observation_sequence:
            return 0.0
        
        # Forward algorithm
        alpha = np.zeros((len(observation_sequence), self.n_states))
        
        # Initialize
        emission_probs = self._compute_emission_probabilities(observation_sequence[0])
        alpha[0] = self.initial_state_probs * emission_probs
        
        # Forward pass
        for t in range(1, len(observation_sequence)):
            emission_probs = self._compute_emission_probabilities(observation_sequence[t])
            
            for j in range(self.n_states):
                alpha[t, j] = emission_probs[j] * np.sum(
                    alpha[t-1] * self.transition_matrix[:, j]
                )
        
        # Compute log-likelihood
        likelihood = np.sum(alpha[-1])
        return np.log(likelihood + 1e-10)
    
    def get_state_statistics(self) -> Dict:
        """Get statistics about state transitions."""
        if len(self.state_history) < 2:
            return {'n_states': self.n_states, 'n_transitions': 0}
        
        # Count transitions
        transition_counts = np.zeros((self.n_states, self.n_states))
        
        for i in range(len(self.state_history) - 1):
            from_state = self.state_history[i]
            to_state = self.state_history[i + 1]
            transition_counts[from_state, to_state] += 1
        
        # State occupancy
        state_counts = np.bincount(self.state_history, minlength=self.n_states)
        state_frequencies = state_counts / len(self.state_history)
        
        return {
            'n_states': self.n_states,
            'n_transitions': len(self.state_history) - 1,
            'transition_counts': transition_counts.tolist(),
            'state_frequencies': state_frequencies.tolist(),
            'current_state': self.current_state,
            'current_state_name': self.state_names[self.current_state]
        }
    
    def reset(self):
        """Reset HMM state."""
        self.current_state = 0
        self.state_history.clear()
        self.observation_history.clear()
        
        # Reset to initial parameters
        self.transition_matrix = self._initialize_transition_matrix()
        self.emission_params = self._initialize_emission_params()
        
        logger.info("Reset TaskHMM")

class AdaptiveTaskHMM(TaskHMM):
    """
    Adaptive Task HMM that learns structure online.
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Adaptive parameters
        self.structure_learning_rate = config.get('structure_learning_rate', 0.001)
        self.structure_adaptation = config.get('structure_adaptation', True)
        
        # Sufficient statistics for EM-style updates
        self.transition_counts = np.zeros((self.n_states, self.n_states))
        self.state_counts = np.zeros(self.n_states)
        
        logger.info("Initialized AdaptiveTaskHMM")
    
    def update_structure(self, observation: Dict, posterior_probs: np.ndarray):
        """Update HMM structure based on observation."""
        if not self.structure_adaptation:
            return
        
        # Update sufficient statistics
        self.state_counts += posterior_probs
        
        if len(self.state_history) > 1:
            prev_state = self.state_history[-2]
            
            # Update transition counts
            for j in range(self.n_states):
                self.transition_counts[prev_state, j] += posterior_probs[j]
        
        # Periodically update transition matrix
        if len(self.state_history) % 100 == 0:
            self._update_transition_matrix()
    
    def _update_transition_matrix(self):
        """Update transition matrix from sufficient statistics."""
        # Normalize transition counts
        for i in range(self.n_states):
            row_sum = np.sum(self.transition_counts[i])
            if row_sum > 0:
                new_row = self.transition_counts[i] / row_sum
                
                # Smooth update
                self.transition_matrix[i] = ((1 - self.structure_learning_rate) * 
                                           self.transition_matrix[i] + 
                                           self.structure_learning_rate * new_row)
    
    def update_state(self, observation: Dict) -> Dict:
        """Update state with structure learning."""
        # Call parent method
        result = super().update_state(observation)
        
        # Update structure
        self.update_structure(observation, result['state_probabilities'])
        
        return result
