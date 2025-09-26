"""
Kuramoto Oscillator Model

Implementation of the classic Kuramoto model for studying synchronization
in networks of phase oscillators.

References:
- Kuramoto, Y. (1984). Chemical Oscillations, Waves, and Turbulence
- Acebrón et al. (2005). The Kuramoto model: A simple paradigm for synchronization phenomena
"""

import numpy as np
from typing import Dict, Any, Optional
from ..network_base import NetworkSystem, create_network_topology


def kuramoto_dynamics(t: float, state: np.ndarray, omega: float = 1.0, **kwargs) -> np.ndarray:
    """
    Individual Kuramoto oscillator dynamics.
    
    For a single oscillator:
    dθ/dt = ω
    
    Args:
        t: Time (not used, autonomous system)
        state: [theta] - phase of oscillator
        omega: Natural frequency
        
    Returns:
        Time derivative [dθ/dt]
    """
    if len(state) == 1:
        # Pure phase oscillator
        return np.array([omega])
    else:
        # Extended state (theta, x, y) for visualization
        theta = state[0]
        return np.array([omega, 0, 0])  # Only phase evolves


def kuramoto_coupling(state_i: np.ndarray, state_j: np.ndarray, 
                     **params) -> np.ndarray:
    """
    Kuramoto coupling function between two oscillators.
    
    Coupling term: K * sin(θⱼ - θᵢ)
    
    Args:
        state_i: State of oscillator i [theta_i] or [theta_i, x_i, y_i]
        state_j: State of oscillator j [theta_j] or [theta_j, x_j, y_j]
        
    Returns:
        Coupling contribution to oscillator i
    """
    theta_i = state_i[0]
    theta_j = state_j[0]
    
    coupling_strength = params.get('coupling_strength', 1.0)
    phase_diff = theta_j - theta_i
    
    if len(state_i) == 1:
        # Pure phase oscillator
        return np.array([coupling_strength * np.sin(phase_diff)])
    else:
        # Extended state for visualization
        return np.array([coupling_strength * np.sin(phase_diff), 0, 0])


class KuramotoOscillator:
    """
    Factory class for creating Kuramoto oscillator networks.
    
    This class provides convenient methods for setting up Kuramoto oscillator
    networks with different topologies and parameters.
    """
    
    @staticmethod
    def create_network(num_nodes: int = 10,
                      topology_type: str = 'ring',
                      coupling_strength: float = 1.0,
                      omega_mean: float = 1.0,
                      omega_std: float = 0.1,
                      seed: Optional[int] = 42,
                      **topology_kwargs) -> NetworkSystem:
        """
        Create a Kuramoto oscillator network.
        
        Args:
            num_nodes: Number of oscillators
            topology_type: Network topology ('ring', 'small_world', 'scale_free', etc.)
            coupling_strength: Global coupling strength K
            omega_mean: Mean natural frequency
            omega_std: Standard deviation of natural frequencies
            seed: Random seed for reproducibility
            **topology_kwargs: Additional parameters for topology creation
            
        Returns:
            NetworkSystem object for Kuramoto network
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Create network topology
        topology = create_network_topology(topology_type, num_nodes, **topology_kwargs)
        
        # Generate natural frequencies for each node
        natural_frequencies = np.random.normal(omega_mean, omega_std, num_nodes)
        
        # Create node parameters dictionary
        node_params = {
            'omega': omega_mean,  # Will be overridden per node
            'coupling_strength': coupling_strength
        }
        
        # Create network system
        network = NetworkSystem(
            node_dynamics=kuramoto_dynamics,
            coupling_function=kuramoto_coupling,
            topology=topology,
            node_params=node_params,
            coupling_strength=coupling_strength,
            name=f"Kuramoto Network ({topology_type})",
            description=f"Network of {num_nodes} Kuramoto oscillators with {topology_type} topology"
        )
        
        # Store natural frequencies as network attribute
        network.natural_frequencies = natural_frequencies
        
        return network
    
    @staticmethod
    def create_ring_network(num_nodes: int = 10, coupling_strength: float = 1.0) -> NetworkSystem:
        """Create a ring-coupled Kuramoto network."""
        return KuramotoOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='ring', 
            coupling_strength=coupling_strength
        )
    
    @staticmethod
    def create_small_world_network(num_nodes: int = 10, coupling_strength: float = 1.0,
                                  k: int = 4, p: float = 0.3) -> NetworkSystem:
        """Create a small-world Kuramoto network."""
        return KuramotoOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='small_world',
            coupling_strength=coupling_strength,
            k=k, p=p
        )
    
    @staticmethod
    def create_all_to_all_network(num_nodes: int = 10, coupling_strength: float = 1.0) -> NetworkSystem:
        """Create an all-to-all coupled Kuramoto network."""
        return KuramotoOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='complete',
            coupling_strength=coupling_strength
        )


def create_kuramoto_initial_conditions(num_nodes: int, 
                                     distribution: str = 'uniform',
                                     **kwargs) -> np.ndarray:
    """
    Create initial conditions for Kuramoto oscillator network.
    
    Args:
        num_nodes: Number of oscillators
        distribution: 'uniform', 'random', 'clustered'
        **kwargs: Additional parameters for distributions
        
    Returns:
        Initial phase array
    """
    if distribution == 'uniform':
        # Uniformly distributed phases
        return np.linspace(0, 2*np.pi, num_nodes, endpoint=False)
    
    elif distribution == 'random':
        # Random phases
        return np.random.uniform(0, 2*np.pi, num_nodes)
    
    elif distribution == 'clustered':
        # Two clusters of phases
        cluster_size = num_nodes // 2
        cluster1 = np.random.normal(0, 0.1, cluster_size)
        cluster2 = np.random.normal(np.pi, 0.1, num_nodes - cluster_size)
        return np.concatenate([cluster1, cluster2])
    
    else:
        raise ValueError(f"Unknown distribution: {distribution}")