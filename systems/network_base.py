"""
Base classes for network dynamical systems.

This module provides the foundation for all network-based dynamical systems
in the NetworkDynamics framework.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from typing import Dict, List, Tuple, Optional, Callable, Any
import networkx as nx


class NetworkSystem:
    """
    Base class for network dynamical systems.
    
    This class provides a unified interface for simulating networks of coupled
    oscillators, managing network topology, and applying stimulation protocols.
    """
    
    def __init__(self, 
                 node_dynamics: Callable,
                 coupling_function: Callable,
                 topology: nx.Graph,
                 node_params: Dict[str, Any] = None,
                 coupling_strength: float = 1.0,
                 name: str = "Network System",
                 description: str = "Network of coupled oscillators"):
        """
        Initialize a network dynamical system.
        
        Args:
            node_dynamics: Function defining individual node dynamics
            coupling_function: Function defining coupling between nodes
            topology: NetworkX graph defining network structure
            node_params: Parameters for individual nodes
            coupling_strength: Global coupling strength
            name: Name of the network system
            description: Description of the system
        """
        self.node_dynamics = node_dynamics
        self.coupling_function = coupling_function
        self.topology = topology
        self.node_params = node_params or {}
        self.coupling_strength = coupling_strength
        self.name = name
        self.description = description
        
        # Network properties
        self.num_nodes = len(topology.nodes())
        self.adjacency_matrix = nx.adjacency_matrix(topology).toarray()
        self.node_dim = self._get_node_dimension()
        self.total_dim = self.num_nodes * self.node_dim
        
        # Default initial conditions
        self.default_initial = self._generate_default_initial()
    
    def _get_node_dimension(self) -> int:
        """Get the dimensionality of individual nodes."""
        # Test with dummy state to determine node dimension
        test_state = np.array([0.0, 0.0])  # Assume 2D nodes by default
        try:
            result = self.node_dynamics(0, test_state, **self.node_params)
            return len(result)
        except:
            return 2  # Default to 2D if test fails
    
    def _generate_default_initial(self) -> np.ndarray:
        """Generate default initial conditions for the network."""
        # Random initial conditions for each node
        np.random.seed(42)  # Reproducible
        return np.random.uniform(-1, 1, self.total_dim)
    
    def network_dynamics(self, t: float, state: np.ndarray, 
                        stimulation: Optional[Callable] = None) -> np.ndarray:
        """
        Compute the full network dynamics.
        
        Args:
            t: Current time
            state: Current state of all nodes (flattened)
            stimulation: Optional stimulation function
            
        Returns:
            Time derivative of the network state
        """
        # Reshape state to (num_nodes, node_dim)
        state_matrix = state.reshape(self.num_nodes, self.node_dim)
        derivatives = np.zeros_like(state_matrix)
        
        # Compute dynamics for each node
        for i in range(self.num_nodes):
            node_state = state_matrix[i]
            
            # Individual node dynamics
            node_deriv = self.node_dynamics(t, node_state, **self.node_params)
            
            # Coupling effects from neighbors
            coupling_effect = np.zeros(self.node_dim)
            for j in range(self.num_nodes):
                if self.adjacency_matrix[i, j] > 0:  # Connected nodes
                    coupling_effect += self.coupling_function(
                        node_state, state_matrix[j], **self.node_params
                    )
            
            # Apply coupling strength
            coupling_effect *= self.coupling_strength
            
            # Apply stimulation if provided
            stimulation_effect = np.zeros(self.node_dim)
            if stimulation is not None:
                stimulation_effect = stimulation(t, i, node_state)
            
            # Total derivative
            derivatives[i] = node_deriv + coupling_effect + stimulation_effect
        
        return derivatives.flatten()
    
    def simulate(self, t_span: List[float], initial_conditions: Optional[np.ndarray] = None,
                dt: float = 0.01, stimulation: Optional[Callable] = None,
                method: str = 'RK45') -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate the network dynamics.
        
        Args:
            t_span: [start_time, end_time]
            initial_conditions: Initial state (if None, uses default)
            dt: Time step for output
            stimulation: Optional stimulation protocol
            method: Integration method
            
        Returns:
            Tuple of (time_points, trajectory)
        """
        if initial_conditions is None:
            initial_conditions = self.default_initial
        
        # Time points for output
        t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
        
        # Solve the ODE
        def dynamics_wrapper(t, y):
            return self.network_dynamics(t, y, stimulation)
        
        solution = solve_ivp(
            dynamics_wrapper,
            t_span,
            initial_conditions,
            t_eval=t_eval,
            method=method,
            rtol=1e-8,
            atol=1e-11
        )
        
        if not solution.success:
            raise RuntimeError(f"Integration failed: {solution.message}")
        
        return solution.t, solution.y.T
    
    def plot_network_topology(self, figsize: Tuple[int, int] = (10, 8),
                             node_colors: Optional[List] = None,
                             save_path: Optional[str] = None) -> None:
        """
        Plot the network topology.
        
        Args:
            figsize: Figure size
            node_colors: Colors for nodes (optional)
            save_path: Path to save figure (optional)
        """
        plt.figure(figsize=figsize)
        
        # Use spring layout for nice visualization
        pos = nx.spring_layout(self.topology, seed=42)
        
        # Draw network
        nx.draw(self.topology, pos, 
                node_color=node_colors or 'lightblue',
                node_size=500,
                with_labels=True,
                font_size=10,
                font_weight='bold',
                edge_color='gray',
                width=2)
        
        plt.title(f'{self.name} - Network Topology\n{self.num_nodes} nodes, '
                 f'{self.topology.number_of_edges()} edges', 
                 fontsize=14, fontweight='bold')
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def compute_order_parameter(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Compute Kuramoto order parameter for synchronization analysis.
        
        Args:
            trajectory: Network trajectory (time_points, total_dim)
            
        Returns:
            Order parameter time series
        """
        # Reshape to (time_points, num_nodes, node_dim)
        traj_matrix = trajectory.reshape(trajectory.shape[0], self.num_nodes, self.node_dim)
        
        # For phase oscillators, compute complex order parameter
        if self.node_dim >= 2:  # Assume first dimension is phase-like
            phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
            complex_order = np.mean(np.exp(1j * phases), axis=1)
            return np.abs(complex_order)
        else:
            # For 1D systems, use different synchronization measure
            return np.std(traj_matrix[:, :, 0], axis=1)
    
    def get_network_info(self) -> Dict[str, Any]:
        """Get comprehensive network information."""
        return {
            'name': self.name,
            'description': self.description,
            'num_nodes': self.num_nodes,
            'num_edges': self.topology.number_of_edges(),
            'node_dimension': self.node_dim,
            'total_dimension': self.total_dim,
            'coupling_strength': self.coupling_strength,
            'topology_type': type(self.topology).__name__,
            'node_params': self.node_params
        }


def create_network_topology(topology_type: str, num_nodes: int, 
                          **kwargs) -> nx.Graph:
    """
    Create standard network topologies.
    
    Args:
        topology_type: Type of topology ('ring', 'small_world', 'scale_free', 'complete')
        num_nodes: Number of nodes
        **kwargs: Additional parameters for specific topologies
        
    Returns:
        NetworkX graph object
    """
    if topology_type == 'ring':
        return nx.cycle_graph(num_nodes)
    
    elif topology_type == 'small_world':
        k = kwargs.get('k', 4)  # Each node connected to k nearest neighbors
        p = kwargs.get('p', 0.3)  # Rewiring probability
        return nx.watts_strogatz_graph(num_nodes, k, p)
    
    elif topology_type == 'scale_free':
        m = kwargs.get('m', 2)  # Number of edges to attach from new node
        return nx.barabasi_albert_graph(num_nodes, m)
    
    elif topology_type == 'complete':
        return nx.complete_graph(num_nodes)
    
    elif topology_type == 'random':
        p = kwargs.get('p', 0.1)  # Connection probability
        return nx.erdos_renyi_graph(num_nodes, p)
    
    else:
        raise ValueError(f"Unknown topology type: {topology_type}")


def add_network_noise(trajectory: np.ndarray, noise_level: float = 0.01,
                     seed: Optional[int] = None) -> np.ndarray:
    """
    Add noise to network trajectory data.
    
    Args:
        trajectory: Clean trajectory data
        noise_level: Standard deviation of noise
        seed: Random seed for reproducibility
        
    Returns:
        Noisy trajectory data
    """
    if seed is not None:
        np.random.seed(seed)
    
    noise = np.random.normal(0, noise_level, trajectory.shape)
    return trajectory + noise


def compute_synchronization_metrics(trajectory: np.ndarray, num_nodes: int) -> Dict[str, float]:
    """
    Compute various synchronization metrics for network dynamics.
    
    Args:
        trajectory: Network trajectory (time_points, total_dim)
        num_nodes: Number of nodes in network
        
    Returns:
        Dictionary of synchronization metrics
    """
    # Reshape trajectory
    node_dim = trajectory.shape[1] // num_nodes
    traj_matrix = trajectory.reshape(trajectory.shape[0], num_nodes, node_dim)
    
    metrics = {}
    
    # Global variance (lower = more synchronized)
    metrics['global_variance'] = np.mean(np.var(traj_matrix, axis=1))
    
    # Pairwise correlation (higher = more synchronized)
    correlations = []
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            corr = np.corrcoef(traj_matrix[:, i, 0], traj_matrix[:, j, 0])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
    
    metrics['mean_correlation'] = np.mean(correlations) if correlations else 0.0
    metrics['std_correlation'] = np.std(correlations) if correlations else 0.0
    
    # Order parameter (for phase-like systems)
    if node_dim >= 2:
        phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
        complex_order = np.mean(np.exp(1j * phases), axis=1)
        metrics['order_parameter'] = np.mean(np.abs(complex_order))
    
    return metrics