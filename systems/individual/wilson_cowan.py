"""
Wilson-Cowan Neural Population Model

Implementation of the Wilson-Cowan model for excitatory-inhibitory neural populations.
This model is fundamental for understanding neural network dynamics and seizure generation.

References:
- Wilson & Cowan (1972). Excitatory and inhibitory interactions in localized populations
- Ermentrout & Terman (2010). Mathematical Foundations of Neuroscience
"""

import numpy as np
from typing import Dict, Any, Optional
from ..network_base import NetworkSystem, create_network_topology


def wilson_cowan_dynamics(t: float, state: np.ndarray, 
                         tau_e: float = 1.0, tau_i: float = 1.0,
                         a_ee: float = 1.2, a_ei: float = 1.0,
                         a_ie: float = 1.0, a_ii: float = 0.5,
                         theta_e: float = 0.2, theta_i: float = 0.4,
                         external_input: float = 0.0) -> np.ndarray:
    """
    Wilson-Cowan population dynamics for a single neural population.
    
    dE/dt = (-E + f(a_ee*E - a_ei*I + external_input - theta_e)) / tau_e  
    dI/dt = (-I + f(a_ie*E - a_ii*I - theta_i)) / tau_i
    
    where f(x) = 1/(1 + exp(-x)) is the sigmoid activation function
    
    Args:
        t: Time (not used, autonomous system)
        state: [E, I] - excitatory and inhibitory activities
        tau_e, tau_i: Time constants for E and I populations
        a_ee, a_ei, a_ie, a_ii: Connection strengths
        theta_e, theta_i: Thresholds for activation
        external_input: External drive to excitatory population
        
    Returns:
        Time derivatives [dE/dt, dI/dt]
    """
    E, I = state[:2]
    
    # Sigmoid activation function
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow
    
    # Input to excitatory population
    input_e = a_ee * E - a_ei * I + external_input - theta_e
    
    # Input to inhibitory population  
    input_i = a_ie * E - a_ii * I - theta_i
    
    # Population dynamics
    dE_dt = (-E + sigmoid(input_e)) / tau_e
    dI_dt = (-I + sigmoid(input_i)) / tau_i
    
    return np.array([dE_dt, dI_dt])


def wilson_cowan_coupling(state_i: np.ndarray, state_j: np.ndarray,
                         coupling_type: str = 'excitatory',
                         **params) -> np.ndarray:
    """
    Coupling function between Wilson-Cowan populations.
    
    Args:
        state_i: State of population i [E_i, I_i]
        state_j: State of population j [E_j, I_j] 
        coupling_type: 'excitatory', 'inhibitory', or 'mixed'
        
    Returns:
        Coupling contribution to population i
    """
    E_j, I_j = state_j[:2]
    coupling_strength = params.get('coupling_strength', 0.1)
    
    if coupling_type == 'excitatory':
        # Excitatory coupling (E_j -> E_i)
        return np.array([coupling_strength * E_j, 0.0])
    
    elif coupling_type == 'inhibitory':
        # Inhibitory coupling (E_j -> I_i)
        return np.array([0.0, coupling_strength * E_j])
    
    elif coupling_type == 'mixed':
        # Mixed coupling
        excitatory_coupling = params.get('exc_coupling', 0.1)
        inhibitory_coupling = params.get('inh_coupling', 0.05)
        return np.array([
            excitatory_coupling * E_j,
            inhibitory_coupling * E_j
        ])
    
    else:
        raise ValueError(f"Unknown coupling type: {coupling_type}")


class WilsonCowanUnit:
    """
    Factory class for creating Wilson-Cowan neural population networks.
    """
    
    @staticmethod
    def create_network(num_nodes: int = 10,
                      topology_type: str = 'small_world',
                      coupling_strength: float = 0.1,
                      coupling_type: str = 'excitatory',
                      tau_e: float = 1.0,
                      tau_i: float = 2.0,
                      heterogeneity: float = 0.1,
                      seed: Optional[int] = 42,
                      **topology_kwargs) -> NetworkSystem:
        """
        Create a Wilson-Cowan neural population network.
        
        Args:
            num_nodes: Number of neural populations
            topology_type: Network topology
            coupling_strength: Strength of inter-population coupling
            coupling_type: Type of coupling ('excitatory', 'inhibitory', 'mixed')
            tau_e, tau_i: Time constants
            heterogeneity: Parameter variability across nodes
            seed: Random seed
            
        Returns:
            NetworkSystem object for Wilson-Cowan network
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Create network topology
        topology = create_network_topology(topology_type, num_nodes, **topology_kwargs)
        
        # Create heterogeneous parameters if needed
        if heterogeneity > 0:
            tau_e_dist = np.random.normal(tau_e, heterogeneity * tau_e, num_nodes)
            tau_i_dist = np.random.normal(tau_i, heterogeneity * tau_i, num_nodes)
        else:
            tau_e_dist = [tau_e] * num_nodes
            tau_i_dist = [tau_i] * num_nodes
        
        # Node parameters
        node_params = {
            'tau_e': tau_e,
            'tau_i': tau_i, 
            'a_ee': 1.2,
            'a_ei': 1.0,
            'a_ie': 1.0,
            'a_ii': 0.5,
            'theta_e': 0.2,
            'theta_i': 0.4,
            'external_input': 0.0,
            'coupling_type': coupling_type,
            'coupling_strength': coupling_strength
        }
        
        # Create network system
        network = NetworkSystem(
            node_dynamics=wilson_cowan_dynamics,
            coupling_function=wilson_cowan_coupling,
            topology=topology,
            node_params=node_params,
            coupling_strength=coupling_strength,
            name=f"Wilson-Cowan Network ({topology_type})",
            description=f"Network of {num_nodes} Wilson-Cowan populations with {coupling_type} coupling"
        )
        
        # Store parameter distributions
        network.tau_e_dist = tau_e_dist
        network.tau_i_dist = tau_i_dist
        
        return network
    
    @staticmethod
    def create_seizure_network(num_nodes: int = 6, coupling_strength: float = 0.2) -> NetworkSystem:
        """
        Create a Wilson-Cowan network configured for seizure-like dynamics.
        
        This configuration uses parameters known to produce seizure-like oscillations
        with high excitability and potential for synchronization.
        """
        return WilsonCowanUnit.create_network(
            num_nodes=num_nodes,
            topology_type='small_world',
            coupling_strength=coupling_strength,
            coupling_type='mixed',
            tau_e=0.5,  # Faster excitatory dynamics
            tau_i=1.5,  # Slower inhibitory dynamics
            heterogeneity=0.2,  # Some parameter variation
            k=3, p=0.4  # Small-world parameters
        )


def create_wilson_cowan_initial_conditions(num_nodes: int,
                                         condition_type: str = 'random_low') -> np.ndarray:
    """
    Create initial conditions for Wilson-Cowan network.
    
    Args:
        num_nodes: Number of populations
        condition_type: 'random_low', 'random_high', 'mixed'
        
    Returns:
        Initial state array [E1, I1, E2, I2, ..., En, In]
    """
    if condition_type == 'random_low':
        # Low activity state (pre-ictal like)
        E_init = np.random.uniform(0.1, 0.3, num_nodes)
        I_init = np.random.uniform(0.1, 0.3, num_nodes)
    
    elif condition_type == 'random_high':
        # High activity state (ictal like)
        E_init = np.random.uniform(0.6, 0.9, num_nodes)
        I_init = np.random.uniform(0.3, 0.6, num_nodes)
    
    elif condition_type == 'mixed':
        # Mixed state - some nodes active, some not
        E_init = np.random.uniform(0.1, 0.8, num_nodes)
        I_init = np.random.uniform(0.1, 0.5, num_nodes)
    
    else:
        raise ValueError(f"Unknown condition type: {condition_type}")
    
    # Interleave E and I values
    initial_state = np.zeros(2 * num_nodes)
    initial_state[0::2] = E_init  # Even indices: E
    initial_state[1::2] = I_init  # Odd indices: I
    
    return initial_state