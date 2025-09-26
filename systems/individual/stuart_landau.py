"""
Stuart-Landau Oscillator Model

Implementation of the Stuart-Landau model for studying amplitude and phase dynamics.
This model is particularly relevant for seizure research as it captures the transition
from quiescent to oscillatory states through Hopf bifurcations.

The Stuart-Landau equation: dz/dt = (μ + iω)z - |z|²z
where z = r*e^(iφ) represents amplitude (r) and phase (φ) dynamics.

References:
- Strogatz, S. (2014). Nonlinear Dynamics and Chaos
- Pikovsky et al. (2001). Synchronization: A Universal Concept in Nonlinear Sciences
- Breakspear, M. (2017). Dynamic models of large-scale brain activity
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from ..network_base import NetworkSystem, create_network_topology


def stuart_landau_dynamics(t: float, state: np.ndarray, 
                          mu: float = 0.1, omega: float = 1.0, 
                          **kwargs) -> np.ndarray:
    """
    Stuart-Landau oscillator dynamics in Cartesian coordinates.
    
    The complex Stuart-Landau equation dz/dt = (μ + iω)z - |z|²z
    is implemented in Cartesian form with z = x + iy:
    
    dx/dt = μx - ωy - x(x² + y²)
    dy/dt = μy + ωx - y(x² + y²)
    
    Args:
        t: Time (not used, autonomous system)
        state: [x, y] where z = x + iy
        mu: Bifurcation parameter (μ > 0 → oscillatory, μ < 0 → fixed point)
        omega: Natural frequency
        **kwargs: Additional parameters (ignored)
        
    Returns:
        Time derivatives [dx/dt, dy/dt]
    """
    x, y = state[:2]
    
    # Amplitude squared
    r_squared = x*x + y*y
    
    # Stuart-Landau dynamics
    dx_dt = mu * x - omega * y - x * r_squared
    dy_dt = mu * y + omega * x - y * r_squared
    
    return np.array([dx_dt, dy_dt])


def stuart_landau_coupling(state_i: np.ndarray, state_j: np.ndarray,
                          coupling_type: str = 'phase',
                          **params) -> np.ndarray:
    """
    Coupling function between Stuart-Landau oscillators.
    
    Args:
        state_i: State of oscillator i [x_i, y_i]
        state_j: State of oscillator j [x_j, y_j]
        coupling_type: 'phase', 'amplitude', 'diffusive', or 'complex'
        **params: Additional coupling parameters
        
    Returns:
        Coupling contribution to oscillator i
    """
    x_i, y_i = state_i[:2]
    x_j, y_j = state_j[:2]
    
    coupling_strength = params.get('coupling_strength', 0.1)
    
    if coupling_type == 'phase':
        # Phase coupling: K * r_i * sin(φ_j - φ_i)
        # In Cartesian: K * r_i * Im(z_j * conj(z_i) / |z_i|)
        r_i = np.sqrt(x_i*x_i + y_i*y_i)
        r_j = np.sqrt(x_j*x_j + y_j*y_j)
        
        if r_i > 1e-10:  # Avoid division by zero
            # z_j * conj(z_i) = (x_j + iy_j)(x_i - iy_i) = (x_j*x_i + y_j*y_i) + i(y_j*x_i - x_j*y_i)
            cross_product = y_j*x_i - x_j*y_i
            coupling_term = coupling_strength * cross_product / r_i
            
            # Apply to both components
            return np.array([-y_i * coupling_term / r_i, x_i * coupling_term / r_i])
        else:
            return np.array([0.0, 0.0])
    
    elif coupling_type == 'amplitude':
        # Amplitude coupling: K * (r_j - r_i) * z_i/|z_i|
        r_i = np.sqrt(x_i*x_i + y_i*y_i)
        r_j = np.sqrt(x_j*x_j + y_j*y_j)
        
        if r_i > 1e-10:
            amplitude_diff = r_j - r_i
            return coupling_strength * amplitude_diff * np.array([x_i/r_i, y_i/r_i])
        else:
            return np.array([0.0, 0.0])
    
    elif coupling_type == 'diffusive':
        # Diffusive coupling: K * (z_j - z_i)
        return coupling_strength * np.array([x_j - x_i, y_j - y_i])
    
    elif coupling_type == 'complex':
        # Complex coupling combining phase and amplitude effects
        phase_coupling_strength = params.get('phase_coupling', 0.1)
        amplitude_coupling_strength = params.get('amplitude_coupling', 0.05)
        
        # Phase component
        r_i = np.sqrt(x_i*x_i + y_i*y_i)
        if r_i > 1e-10:
            cross_product = y_j*x_i - x_j*y_i
            phase_term = phase_coupling_strength * cross_product / r_i
            phase_contribution = np.array([-y_i * phase_term / r_i, x_i * phase_term / r_i])
        else:
            phase_contribution = np.array([0.0, 0.0])
        
        # Amplitude component
        r_j = np.sqrt(x_j*x_j + y_j*y_j)
        if r_i > 1e-10:
            amplitude_diff = r_j - r_i
            amplitude_contribution = amplitude_coupling_strength * amplitude_diff * np.array([x_i/r_i, y_i/r_i])
        else:
            amplitude_contribution = np.array([0.0, 0.0])
        
        return phase_contribution + amplitude_contribution
    
    else:
        raise ValueError(f"Unknown coupling type: {coupling_type}")


class StuartLandauOscillator:
    """
    Factory class for creating Stuart-Landau oscillator networks.
    
    Stuart-Landau oscillators are ideal for seizure research as they model
    both amplitude and phase dynamics, capturing oscillation onset/offset.
    """
    
    @staticmethod
    def create_network(num_nodes: int = 10,
                      topology_type: str = 'small_world',
                      coupling_strength: float = 0.1,
                      coupling_type: str = 'phase',
                      mu_mean: float = 0.1,
                      mu_std: float = 0.02,
                      omega_mean: float = 1.0,
                      omega_std: float = 0.1,
                      heterogeneity: float = 0.05,
                      seed: Optional[int] = 42,
                      **topology_kwargs) -> NetworkSystem:
        """
        Create a Stuart-Landau oscillator network.
        
        Args:
            num_nodes: Number of oscillators
            topology_type: Network topology
            coupling_strength: Inter-oscillator coupling strength
            coupling_type: Type of coupling ('phase', 'amplitude', 'diffusive', 'complex')
            mu_mean: Mean bifurcation parameter (μ > 0 → oscillatory)
            mu_std: Standard deviation of bifurcation parameters
            omega_mean: Mean natural frequency
            omega_std: Standard deviation of frequencies
            heterogeneity: Parameter heterogeneity across nodes
            seed: Random seed
            **topology_kwargs: Additional parameters for topology creation
            
        Returns:
            NetworkSystem object for Stuart-Landau network
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Create network topology
        topology = create_network_topology(topology_type, num_nodes, **topology_kwargs)
        
        # Generate heterogeneous parameters
        mu_values = np.random.normal(mu_mean, mu_std, num_nodes)
        omega_values = np.random.normal(omega_mean, omega_std, num_nodes)
        
        # Ensure some diversity in bifurcation parameters
        if heterogeneity > 0:
            mu_values += np.random.normal(0, heterogeneity * mu_mean, num_nodes)
            omega_values += np.random.normal(0, heterogeneity * omega_mean, num_nodes)
        
        # Node parameters (will be averaged - individual variations stored separately)
        node_params = {
            'mu': mu_mean,
            'omega': omega_mean,
            'coupling_type': coupling_type,
            'coupling_strength': coupling_strength,
            'phase_coupling': topology_kwargs.get('phase_coupling', coupling_strength),
            'amplitude_coupling': topology_kwargs.get('amplitude_coupling', coupling_strength * 0.5)
        }
        
        # Create network system
        network = NetworkSystem(
            node_dynamics=stuart_landau_dynamics,
            coupling_function=stuart_landau_coupling,
            topology=topology,
            node_params=node_params,
            coupling_strength=coupling_strength,
            name=f"Stuart-Landau Network ({topology_type})",
            description=f"Network of {num_nodes} Stuart-Landau oscillators with {coupling_type} coupling"
        )
        
        # Store parameter distributions
        network.mu_values = mu_values
        network.omega_values = omega_values
        network.coupling_type = coupling_type
        
        return network
    
    @staticmethod
    def create_seizure_onset_network(num_nodes: int = 6, 
                                   coupling_strength: float = 0.15) -> NetworkSystem:
        """
        Create Stuart-Landau network configured for seizure onset dynamics.
        
        Uses parameters that promote oscillation onset similar to seizure initiation.
        """
        return StuartLandauOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='small_world',
            coupling_strength=coupling_strength,
            coupling_type='complex',  # Both phase and amplitude coupling
            mu_mean=0.05,  # Close to bifurcation threshold
            mu_std=0.02,   # Some variability in onset
            omega_mean=2.0,  # Higher frequency (seizure-like)
            omega_std=0.3,   # Frequency variability
            heterogeneity=0.1,
            k=3, p=0.3  # Small-world parameters
        )
    
    @staticmethod
    def create_amplitude_death_network(num_nodes: int = 8,
                                     coupling_strength: float = 0.2) -> NetworkSystem:
        """
        Create Stuart-Landau network that exhibits amplitude death.
        
        Strong diffusive coupling can suppress oscillations (amplitude death),
        relevant for seizure termination studies.
        """
        return StuartLandauOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='complete',  # All-to-all for strong coupling
            coupling_strength=coupling_strength,
            coupling_type='diffusive',
            mu_mean=0.2,   # Oscillatory regime
            mu_std=0.05,
            omega_mean=1.0,
            omega_std=0.2,
            heterogeneity=0.0  # Homogeneous for clear amplitude death
        )
    
    @staticmethod
    def create_chimera_network(num_nodes: int = 20,
                             coupling_strength: float = 0.1) -> NetworkSystem:
        """
        Create Stuart-Landau network for chimera state studies.
        
        Chimera states (coexisting sync/async regions) are relevant
        for understanding partial seizures.
        """
        if num_nodes < 10:
            raise ValueError("Chimera networks require at least 10 nodes")
        
        return StuartLandauOscillator.create_network(
            num_nodes=num_nodes,
            topology_type='ring',  # Ring topology for chimeras
            coupling_strength=coupling_strength,
            coupling_type='phase',
            mu_mean=0.1,
            mu_std=0.01,  # Low variability
            omega_mean=1.0,
            omega_std=0.15,  # Moderate frequency spread
            heterogeneity=0.02
        )


def create_stuart_landau_initial_conditions(num_nodes: int,
                                          condition_type: str = 'random',
                                          amplitude_range: Tuple[float, float] = (0.1, 1.0),
                                          **kwargs) -> np.ndarray:
    """
    Create initial conditions for Stuart-Landau oscillator network.
    
    Args:
        num_nodes: Number of oscillators
        condition_type: 'random', 'clustered', 'amplitude_death', 'near_onset'
        amplitude_range: Range of initial amplitudes
        **kwargs: Additional parameters for specific conditions
        
    Returns:
        Initial state array [x1, y1, x2, y2, ..., xn, yn]
    """
    np.random.seed(kwargs.get('seed', 42))
    
    if condition_type == 'random':
        # Random amplitudes and phases
        amplitudes = np.random.uniform(amplitude_range[0], amplitude_range[1], num_nodes)
        phases = np.random.uniform(0, 2*np.pi, num_nodes)
        
        x_init = amplitudes * np.cos(phases)
        y_init = amplitudes * np.sin(phases)
    
    elif condition_type == 'clustered':
        # Two clusters with different amplitudes/phases
        cluster_size = num_nodes // 2
        
        # Cluster 1: Low amplitude, phase around 0
        amp1 = np.random.uniform(0.1, 0.3, cluster_size)
        phase1 = np.random.normal(0, 0.2, cluster_size)
        
        # Cluster 2: High amplitude, phase around π
        amp2 = np.random.uniform(0.7, 1.0, num_nodes - cluster_size)
        phase2 = np.random.normal(np.pi, 0.2, num_nodes - cluster_size)
        
        amplitudes = np.concatenate([amp1, amp2])
        phases = np.concatenate([phase1, phase2])
        
        x_init = amplitudes * np.cos(phases)
        y_init = amplitudes * np.sin(phases)
    
    elif condition_type == 'amplitude_death':
        # Small random perturbations around origin (for amplitude death studies)
        x_init = np.random.normal(0, 0.01, num_nodes)
        y_init = np.random.normal(0, 0.01, num_nodes)
    
    elif condition_type == 'near_onset':
        # Near oscillation onset (small amplitudes, random phases)
        amplitudes = np.random.uniform(0.01, 0.1, num_nodes)
        phases = np.random.uniform(0, 2*np.pi, num_nodes)
        
        x_init = amplitudes * np.cos(phases)
        y_init = amplitudes * np.sin(phases)
    
    elif condition_type == 'chimera_seed':
        # Initial conditions that promote chimera states
        # Half synchronized, half incoherent
        half = num_nodes // 2
        
        # Synchronized half
        sync_amplitude = np.random.uniform(0.8, 1.0, half)
        sync_phase = np.random.normal(0, 0.1, half)  # Tightly clustered phases
        
        # Incoherent half
        incoherent_amplitude = np.random.uniform(0.3, 0.8, num_nodes - half)
        incoherent_phase = np.random.uniform(0, 2*np.pi, num_nodes - half)
        
        amplitudes = np.concatenate([sync_amplitude, incoherent_amplitude])
        phases = np.concatenate([sync_phase, incoherent_phase])
        
        x_init = amplitudes * np.cos(phases)
        y_init = amplitudes * np.sin(phases)
    
    else:
        raise ValueError(f"Unknown condition type: {condition_type}")
    
    # Interleave x and y values [x1, y1, x2, y2, ...]
    initial_state = np.zeros(2 * num_nodes)
    initial_state[0::2] = x_init  # Even indices: x
    initial_state[1::2] = y_init  # Odd indices: y
    
    return initial_state


def compute_stuart_landau_metrics(trajectory: np.ndarray, num_nodes: int) -> Dict[str, Any]:
    """
    Compute specialized metrics for Stuart-Landau networks.
    
    Args:
        trajectory: Network trajectory (time_points, total_dim)
        num_nodes: Number of oscillators
        
    Returns:
        Dictionary of Stuart-Landau specific metrics
    """
    # Reshape trajectory
    traj_matrix = trajectory.reshape(trajectory.shape[0], num_nodes, 2)
    
    # Extract complex representation
    z_complex = traj_matrix[:, :, 0] + 1j * traj_matrix[:, :, 1]
    
    # Amplitudes and phases
    amplitudes = np.abs(z_complex)
    phases = np.angle(z_complex)
    
    metrics = {}
    
    # Amplitude metrics
    metrics['mean_amplitude'] = float(np.mean(amplitudes[-1, :]))  # Final amplitudes
    metrics['amplitude_variance'] = float(np.var(amplitudes[-1, :]))
    metrics['amplitude_range'] = float(np.max(amplitudes[-1, :]) - np.min(amplitudes[-1, :]))
    
    # Phase metrics
    final_phases = phases[-1, :]
    metrics['phase_coherence'] = float(abs(np.mean(np.exp(1j * final_phases))))
    metrics['phase_variance'] = float(np.var(np.angle(np.exp(1j * final_phases))))
    
    # Oscillation detection
    metrics['oscillating_nodes'] = int(np.sum(amplitudes[-1, :] > 0.1))
    metrics['quiescent_nodes'] = int(np.sum(amplitudes[-1, :] <= 0.1))
    
    # Synchronization types
    # Check for amplitude death
    if np.all(amplitudes[-1, :] < 0.1):
        metrics['synchronization_type'] = 'amplitude_death'
    elif metrics['phase_coherence'] > 0.9 and np.all(amplitudes[-1, :] > 0.1):
        metrics['synchronization_type'] = 'complete_synchronization'
    elif metrics['phase_coherence'] > 0.5:
        metrics['synchronization_type'] = 'partial_synchronization'
    else:
        metrics['synchronization_type'] = 'incoherent'
    
    # Time evolution metrics
    amplitude_evolution = np.mean(amplitudes, axis=1)
    phase_coherence_evolution = np.abs(np.mean(np.exp(1j * phases), axis=1))
    
    metrics['amplitude_growth_rate'] = float(np.mean(np.diff(amplitude_evolution[:50]))) if len(amplitude_evolution) > 50 else 0.0
    metrics['synchronization_time'] = float(np.argmax(phase_coherence_evolution > 0.8) * 
                                          (trajectory.shape[0] / len(phase_coherence_evolution))) if np.any(phase_coherence_evolution > 0.8) else float('inf')
    
    return metrics


def analyze_stuart_landau_bifurcations(network, mu_range: Tuple[float, float],
                                     num_mu_points: int = 50,
                                     simulation_time: float = 50.0) -> Dict[str, Any]:
    """
    Analyze bifurcation behavior in Stuart-Landau network.
    
    Sweeps bifurcation parameter μ to find critical points for oscillation onset.
    Useful for understanding seizure onset thresholds.
    
    Args:
        network: Stuart-Landau NetworkSystem
        mu_range: Range of μ values to test
        num_mu_points: Number of μ values to test
        simulation_time: Simulation time for each μ value
        
    Returns:
        Bifurcation analysis results
    """
    mu_values = np.linspace(mu_range[0], mu_range[1], num_mu_points)
    
    results = {
        'mu_values': mu_values,
        'final_amplitudes': [],
        'synchronization_levels': [],
        'oscillation_onsets': []
    }
    
    print(f"Analyzing bifurcations: {num_mu_points} μ values from {mu_range[0]} to {mu_range[1]}")
    
    for i, mu in enumerate(mu_values):
        # Update network parameters
        network.node_params['mu'] = mu
        
        # Simulate
        try:
            t, traj = network.simulate([0, simulation_time], dt=0.1)
            
            # Analyze final state
            traj_matrix = traj.reshape(len(t), network.num_nodes, 2)
            final_amplitudes = np.sqrt(traj_matrix[-1, :, 0]**2 + traj_matrix[-1, :, 1]**2)
            
            # Check for oscillations
            amplitude_threshold = 0.1
            oscillating = np.sum(final_amplitudes > amplitude_threshold)
            
            # Synchronization
            final_phases = np.arctan2(traj_matrix[-1, :, 1], traj_matrix[-1, :, 0])
            sync_level = abs(np.mean(np.exp(1j * final_phases)))
            
            results['final_amplitudes'].append(float(np.mean(final_amplitudes)))
            results['synchronization_levels'].append(float(sync_level))
            results['oscillation_onsets'].append(oscillating)
            
        except:
            # Failed simulation (likely unstable)
            results['final_amplitudes'].append(float('nan'))
            results['synchronization_levels'].append(float('nan'))
            results['oscillation_onsets'].append(0)
        
        if i % 10 == 0:
            print(f"  Progress: {i+1}/{num_mu_points}")
    
    # Find critical point
    onset_counts = np.array(results['oscillation_onsets'])
    critical_idx = np.argmax(onset_counts > network.num_nodes // 2)  # 50% oscillating
    results['critical_mu'] = float(mu_values[critical_idx]) if critical_idx > 0 else float('nan')
    
    print(f"✅ Bifurcation analysis complete")
    print(f"   Critical μ ≈ {results['critical_mu']:.3f}")
    
    return results


# Enhanced network creation with parameter validation
def create_seizure_relevant_stuart_landau_network(num_nodes: int = 8,
                                                coupling_strength: float = 0.12,
                                                seizure_threshold: float = 0.08) -> NetworkSystem:
    """
    Create Stuart-Landau network specifically for seizure research.
    
    Parameters are chosen to model seizure-like transitions from
    quiescent to oscillatory states.
    
    Args:
        num_nodes: Number of brain regions/oscillators
        coupling_strength: Inter-region coupling
        seizure_threshold: μ value representing seizure onset threshold
        
    Returns:
        NetworkSystem configured for seizure studies
    """
    return StuartLandauOscillator.create_network(
        num_nodes=num_nodes,
        topology_type='small_world',
        coupling_strength=coupling_strength,
        coupling_type='complex',
        mu_mean=seizure_threshold,  # Near seizure threshold
        mu_std=0.01,  # Small variability
        omega_mean=1.5,  # Seizure-relevant frequency
        omega_std=0.2,
        heterogeneity=0.05,
        k=3, p=0.3  # Brain-like small-world structure
    )