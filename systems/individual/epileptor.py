"""
Epileptor Model for Seizure Network Dynamics

Implementation of the Epileptor model - a phenomenological model of seizure dynamics
developed specifically for studying epileptic seizures and their propagation in networks.

References:
- Jirsa et al. (2014). On the nature of seizure dynamics. Brain 137: 2210-2230
- Proix et al. (2014). Permittivity coupling across brain regions determines seizure recruitment
"""

import numpy as np
from typing import Dict, Any, Optional
from ..network_base import NetworkSystem, create_network_topology


def epileptor_dynamics(t: float, state: np.ndarray,
                      x0: float = -1.6, tau0: float = 2857.0, tau1: float = 1.0,
                      tau2: float = 10.0, I_ext1: float = 3.1, I_ext2: float = 0.45,
                      a: float = 1.0, b: float = 3.0, c: float = 1.0,
                      d: float = 5.0, r: float = 0.00035, s: float = 4.0,
                      gamma: float = 0.01, **kwargs) -> np.ndarray:
    """
    Epileptor model dynamics for a single population.
    
    This is a simplified 3D version of the full Epileptor model,
    capturing the essential seizure dynamics.
    
    dx1/dt = y1 - f1(x1) - z + I_ext1
    dy1/dt = (c - d*x1^2 - y1) / tau1  
    dz/dt = (r*(h(x1) - z - 0.1*z^7)) / tau0
    
    where:
    f1(x1) = x1^3 - 3*x1^2 if x1 < 0, else (x1-0.6*(x1-4)^2 if x1 < 0.6, else -0.25*(x1-4)^2)
    h(x1) = x0 + 3/(1 + exp(-(x1+0.5)/0.1))
    
    Args:
        t: Time
        state: [x1, y1, z] - fast variables x1,y1 and slow variable z
        x0: Excitability parameter (controls seizure threshold)
        tau0, tau1, tau2: Time scale parameters
        I_ext1, I_ext2: External inputs
        Other parameters: Model constants
        
    Returns:
        Time derivatives [dx1/dt, dy1/dt, dz/dt]
    """
    x1, y1, z = state[:3]
    
    # Define f1 function (sigmoid-like)
    if x1 < 0:
        f1 = x1**3 - 3*x1**2
    elif x1 < 0.6:
        f1 = x1 - 0.6*(x1 - 4)**2
    else:
        f1 = -0.25*(x1 - 4)**2
    
    # Define h function (slow variable coupling)
    h = x0 + 3.0 / (1.0 + np.exp(-(x1 + 0.5) / 0.1))
    
    # Fast subsystem
    dx1_dt = y1 - f1 - z + I_ext1
    dy1_dt = (c - d*x1**2 - y1) / tau1
    
    # Slow subsystem
    dz_dt = r * (h - z - 0.1*z**7) / tau0
    
    return np.array([dx1_dt, dy1_dt, dz_dt])


def epileptor_coupling(state_i: np.ndarray, state_j: np.ndarray,
                      coupling_type: str = 'linear',
                      **params) -> np.ndarray:
    """
    Coupling function between Epileptor populations.
    
    Args:
        state_i: State of population i [x1_i, y1_i, z_i]
        state_j: State of population j [x1_j, y1_j, z_j]
        coupling_type: 'linear', 'nonlinear', 'permittivity'
        
    Returns:
        Coupling contribution to population i
    """
    x1_j, y1_j, z_j = state_j[:3]
    coupling_strength = params.get('coupling_strength', 0.1)
    
    if coupling_type == 'linear':
        # Linear coupling through fast variable
        return np.array([coupling_strength * x1_j, 0.0, 0.0])
    
    elif coupling_type == 'nonlinear':
        # Nonlinear coupling (sigmoid of difference)
        x1_i = state_i[0]
        coupling_signal = coupling_strength * np.tanh(x1_j - x1_i)
        return np.array([coupling_signal, 0.0, 0.0])
    
    elif coupling_type == 'permittivity':
        # Permittivity coupling (as in Jirsa et al.)
        # Coupling depends on the state of the receiving population
        x1_i = state_i[0]
        permittivity = 1.0 / (1.0 + np.exp(-x1_i))  # Sigmoid permittivity
        coupling_signal = coupling_strength * permittivity * x1_j
        return np.array([coupling_signal, 0.0, 0.0])
    
    else:
        raise ValueError(f"Unknown coupling type: {coupling_type}")


class EpileptorNode:
    """
    Factory class for creating Epileptor networks for seizure modeling.
    """
    
    @staticmethod  
    def create_network(num_nodes: int = 5,
                      topology_type: str = 'small_world',
                      coupling_strength: float = 0.1,
                      coupling_type: str = 'linear',
                      x0_mean: float = -1.6,
                      x0_std: float = 0.1,
                      heterogeneity: float = 0.05,
                      seed: Optional[int] = 42,
                      **topology_kwargs) -> NetworkSystem:
        """
        Create an Epileptor network for seizure dynamics.
        
        Args:
            num_nodes: Number of Epileptor populations
            topology_type: Network topology
            coupling_strength: Inter-population coupling strength
            coupling_type: Type of coupling ('linear', 'nonlinear', 'permittivity')
            x0_mean: Mean excitability parameter
            x0_std: Standard deviation of excitability
            heterogeneity: Parameter heterogeneity across nodes
            seed: Random seed
            
        Returns:
            NetworkSystem object for Epileptor network
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Create network topology
        topology = create_network_topology(topology_type, num_nodes, **topology_kwargs)
        
        # Create heterogeneous excitability parameters
        x0_values = np.random.normal(x0_mean, x0_std, num_nodes)
        
        # Node parameters
        node_params = {
            'x0': x0_mean,  # Will vary per node
            'tau0': 2857.0,
            'tau1': 1.0,
            'tau2': 10.0,
            'I_ext1': 3.1,
            'I_ext2': 0.45,
            'a': 1.0,
            'b': 3.0,
            'c': 1.0,
            'd': 5.0,
            'r': 0.00035,
            's': 4.0,
            'gamma': 0.01,
            'coupling_type': coupling_type,
            'coupling_strength': coupling_strength
        }
        
        # Create network system
        network = NetworkSystem(
            node_dynamics=epileptor_dynamics,
            coupling_function=epileptor_coupling,
            topology=topology,
            node_params=node_params,
            coupling_strength=coupling_strength,
            name=f"Epileptor Network ({topology_type})",
            description=f"Network of {num_nodes} Epileptor populations with {coupling_type} coupling"
        )
        
        # Store excitability parameters
        network.x0_values = x0_values
        
        return network
    
    @staticmethod
    def create_seizure_onset_network(num_nodes: int = 4, 
                                   coupling_strength: float = 0.05) -> NetworkSystem:
        """
        Create an Epileptor network configured for seizure onset dynamics.
        
        This uses parameters that promote seizure initiation and propagation.
        """
        return EpileptorNode.create_network(
            num_nodes=num_nodes,
            topology_type='small_world',
            coupling_strength=coupling_strength,
            coupling_type='permittivity',
            x0_mean=-1.4,  # Closer to seizure threshold
            x0_std=0.05,   # Low variability
            heterogeneity=0.02,
            k=2, p=0.3  # Small-world parameters
        )


def create_epileptor_initial_conditions(num_nodes: int,
                                      condition_type: str = 'pre_ictal') -> np.ndarray:
    """
    Create physiologically relevant initial conditions for Epileptor network.
    
    Args:
        num_nodes: Number of Epileptor populations
        condition_type: 'pre_ictal', 'ictal', 'post_ictal'
        
    Returns:
        Initial state array [x1_1, y1_1, z_1, x1_2, y1_2, z_2, ...]
    """
    if condition_type == 'pre_ictal':
        # Stable inter-ictal state
        x1_init = np.random.uniform(-2.5, -2.0, num_nodes)
        y1_init = np.random.uniform(-1.0, 0.0, num_nodes)
        z_init = np.random.uniform(3.0, 4.0, num_nodes)
    
    elif condition_type == 'ictal':
        # Active seizure state
        x1_init = np.random.uniform(1.0, 3.0, num_nodes)
        y1_init = np.random.uniform(0.0, 2.0, num_nodes)
        z_init = np.random.uniform(3.5, 4.5, num_nodes)
    
    elif condition_type == 'post_ictal':
        # Post-seizure recovery
        x1_init = np.random.uniform(-3.0, -2.5, num_nodes)
        y1_init = np.random.uniform(-2.0, -1.0, num_nodes)
        z_init = np.random.uniform(4.0, 5.0, num_nodes)
    
    else:
        raise ValueError(f"Unknown condition type: {condition_type}")
    
    # Interleave values [x1, y1, z, x1, y1, z, ...]
    initial_state = np.zeros(3 * num_nodes)
    initial_state[0::3] = x1_init  # x1 values
    initial_state[1::3] = y1_init  # y1 values  
    initial_state[2::3] = z_init   # z values
    
    return initial_state