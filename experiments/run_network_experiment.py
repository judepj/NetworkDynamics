"""
Network Experiment Runner

This module provides the main experimental framework for NetworkDynamics,
similar to run_experiment.py in NeuroDynamics but adapted for network systems.
"""

import os
import json
import time
import numpy as np
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

# Import network systems
from systems.individual.kuramoto import KuramotoOscillator
from systems.individual.wilson_cowan import WilsonCowanUnit
from systems.individual.epileptor import EpileptorNode
from systems.individual.stuart_landau import StuartLandauOscillator
from systems.stimulation.pulse_protocols import (
    PulseStimulation, SquareWaveStimulation, SinusoidalStimulation
)

# Import visualization
from visualization.interactive_networks import quick_interactive_network
from visualization.network_plotters import plot_network_topology, plot_synchronization_analysis
from visualization.gephi_export import export_for_gephi


def run_network_experiment(network_type: str, config: Dict[str, Any], 
                         output_dir: str) -> Dict[str, Any]:
    """
    Run a complete network dynamics experiment.
    
    Args:
        network_type: Type of network to create
        config: Experiment configuration
        output_dir: Directory to save results
        
    Returns:
        Dictionary with experiment results
    """
    print(f"🧠 Running NetworkDynamics experiment: {network_type}")
    print(f"📁 Output directory: {output_dir}")
    
    start_time = time.time()
    
    # Create output directory
    experiment_dir = os.path.join(output_dir, network_type)
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Extract configuration sections
    network_config = config.get('network', {})
    stim_config = config.get('stimulation', {})
    sim_config = config.get('simulation', {})
    viz_config = config.get('visualization', {})
    
    # Step 1: Create network
    print("\n🔗 Creating network...")
    network = create_network_from_config(network_type, network_config)
    
    print(f"✅ Network created: {network.name}")
    print(f"   Nodes: {network.num_nodes}")
    print(f"   Edges: {network.topology.number_of_edges()}")
    print(f"   Coupling: {network.coupling_strength}")
    
    # Step 2: Create stimulation protocol
    print("\n⚡ Setting up stimulation...")
    stimulation = create_stimulation_from_config(stim_config, network.num_nodes)
    
    if stimulation:
        print(f"✅ Stimulation: {stimulation.__class__.__name__}")
        print(f"   Targets: {stimulation.target_nodes}")
        print(f"   Amplitude: {stimulation.amplitude}")
    else:
        print("✅ No stimulation (control condition)")
    
    # Step 3: Run simulations
    print("\n🔄 Running simulations...")
    
    # Simulation parameters
    t_span = sim_config.get('t_span', [0, 20])
    dt = sim_config.get('dt', 0.01)
    noise_level = sim_config.get('noise_level', 0.01)
    
    # Control simulation
    print("  Control simulation...")
    t, control_trajectory = network.simulate(t_span, dt=dt)
    
    # Add noise if specified
    if noise_level > 0:
        control_trajectory = add_network_noise(control_trajectory, noise_level)
    
    print(f"✅ Control: {control_trajectory.shape} trajectory")
    
    # Stimulated simulation (if stimulation provided)
    if stimulation:
        print("  Stimulated simulation...")
        t, stim_trajectory = network.simulate(t_span, dt=dt, stimulation=stimulation)
        
        if noise_level > 0:
            stim_trajectory = add_network_noise(stim_trajectory, noise_level)
        
        print(f"✅ Stimulated: {stim_trajectory.shape} trajectory")
    else:
        stim_trajectory = None
    
    # Step 4: Analyze results
    print("\n📊 Analyzing results...")
    
    # Compute synchronization metrics
    control_sync = network.compute_order_parameter(control_trajectory)
    control_metrics = compute_network_metrics(network, control_trajectory)
    
    print(f"✅ Control analysis:")
    print(f"   Final synchronization: {control_sync[-1]:.3f}")
    print(f"   Mean correlation: {control_metrics['mean_correlation']:.3f}")
    
    results = {
        'network_info': network.get_network_info(),
        'simulation_params': {
            't_span': t_span,
            'dt': dt,
            'noise_level': noise_level,
            'num_time_points': len(t)
        },
        'control_metrics': {
            'final_synchronization': float(control_sync[-1]),
            'mean_synchronization': float(np.mean(control_sync)),
            **control_metrics
        },
        'trajectories': {
            'time': t.tolist(),
            'control_sync': control_sync.tolist()
        }
    }
    
    if stimulation and stim_trajectory is not None:
        stim_sync = network.compute_order_parameter(stim_trajectory)
        stim_metrics = compute_network_metrics(network, stim_trajectory)
        
        print(f"✅ Stimulated analysis:")
        print(f"   Final synchronization: {stim_sync[-1]:.3f}")
        print(f"   Stimulation effect: {stim_sync[-1] - control_sync[-1]:+.4f}")
        
        results['stimulation_info'] = stimulation.get_info()
        results['stimulated_metrics'] = {
            'final_synchronization': float(stim_sync[-1]),
            'mean_synchronization': float(np.mean(stim_sync)),
            **stim_metrics
        }
        results['stimulation_effect'] = {
            'sync_difference': float(stim_sync[-1] - control_sync[-1]),
            'mean_sync_difference': float(np.mean(stim_sync - control_sync))
        }
        results['trajectories']['stimulated_sync'] = stim_sync.tolist()
    
    # Step 5: Create visualizations
    print("\n🎨 Creating visualizations...")
    
    visualization_files = {}
    
    # Interactive network visualization
    if viz_config.get('create_interactive', True):
        interactive_path = os.path.join(experiment_dir, 'interactive_network.html')
        trajectory_to_plot = stim_trajectory if stim_trajectory is not None else control_trajectory
        
        html_file = quick_interactive_network(network, trajectory_to_plot, t, interactive_path)
        visualization_files['interactive'] = html_file
        print(f"✅ Interactive visualization: {html_file}")
    
    # Static analysis plots
    if viz_config.get('create_static', True):
        static_path = os.path.join(experiment_dir, 'network_analysis.png')
        create_static_analysis_plot(network, control_trajectory, stim_trajectory, 
                                   t, stimulation, static_path)
        visualization_files['static'] = static_path
        print(f"✅ Static analysis: {static_path}")
    
    # Gephi export
    if viz_config.get('export_gephi', True):
        gephi_dir = os.path.join(experiment_dir, 'gephi_export')
        trajectory_to_export = stim_trajectory if stim_trajectory is not None else control_trajectory
        
        gephi_files = export_for_gephi(network, trajectory_to_export, t, 
                                      network_type, gephi_dir)
        visualization_files['gephi'] = gephi_files
        print(f"✅ Gephi export: {len(gephi_files)} files")
    
    # Step 6: Save results
    print("\n💾 Saving results...")
    
    # Save trajectories
    np.savez(
        os.path.join(experiment_dir, 'trajectories.npz'),
        time=t,
        control=control_trajectory,
        stimulated=stim_trajectory if stim_trajectory is not None else np.array([])
    )
    
    # Save analysis results
    with open(os.path.join(experiment_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Add visualization info to results
    results['visualization_files'] = visualization_files
    results['experiment_duration'] = time.time() - start_time
    
    print(f"✅ Results saved to: {experiment_dir}")
    print(f"✅ Experiment completed in {results['experiment_duration']:.2f} seconds")
    
    return results


def create_network_from_config(network_type: str, config: Dict[str, Any]):
    """Create network from configuration."""
    
    num_nodes = config.get('num_nodes', 10)
    coupling_strength = config.get('coupling_strength', 0.5)
    topology = config.get('topology', 'ring')
    
    if network_type.startswith('kuramoto'):
        if 'ring' in network_type:
            return KuramotoOscillator.create_ring_network(num_nodes, coupling_strength)
        elif 'small_world' in network_type:
            k = config.get('k', 4)
            p = config.get('p', 0.3)
            return KuramotoOscillator.create_small_world_network(
                num_nodes, coupling_strength, k, p
            )
        elif 'complete' in network_type:
            return KuramotoOscillator.create_all_to_all_network(num_nodes, coupling_strength)
        else:
            return KuramotoOscillator.create_network(
                num_nodes, topology, coupling_strength
            )
    
    elif network_type.startswith('wilson_cowan'):
        if 'seizure' in network_type:
            return WilsonCowanUnit.create_seizure_network(num_nodes, coupling_strength)
        else:
            return WilsonCowanUnit.create_network(
                num_nodes, topology, coupling_strength, coupling_type='excitatory'
            )
    
    elif network_type.startswith('epileptor'):
        if 'seizure' in network_type:
            return EpileptorNode.create_seizure_onset_network(num_nodes, coupling_strength)
        else:
            return EpileptorNode.create_network(num_nodes, topology, coupling_strength)
    
    elif network_type.startswith('stuart_landau'):
        if 'seizure' in network_type:
            return StuartLandauOscillator.create_seizure_onset_network(num_nodes, coupling_strength)
        elif 'amplitude_death' in network_type:
            return StuartLandauOscillator.create_amplitude_death_network(num_nodes, coupling_strength)
        elif 'chimera' in network_type:
            return StuartLandauOscillator.create_chimera_network(num_nodes, coupling_strength)
        else:
            return StuartLandauOscillator.create_network(
                num_nodes, topology, coupling_strength, coupling_type='phase'
            )
    
    else:
        raise ValueError(f"Unknown network type: {network_type}")


def create_stimulation_from_config(config: Dict[str, Any], num_nodes: int):
    """Create stimulation protocol from configuration."""
    
    stim_type = config.get('type', 'none')
    
    if stim_type == 'none':
        return None
    
    # Parse target nodes
    target_nodes = config.get('target_nodes', [0])
    if isinstance(target_nodes, str):
        target_nodes = [int(x.strip()) for x in target_nodes.split(',')]
    
    # Validate target nodes
    target_nodes = [n for n in target_nodes if 0 <= n < num_nodes]
    
    if stim_type == 'pulse':
        return PulseStimulation(
            target_nodes=target_nodes,
            amplitude=config.get('amplitude', 1.0),
            pulse_time=config.get('pulse_time', 5.0),
            pulse_width=config.get('pulse_width', 1.0)
        )
    
    elif stim_type == 'square_wave':
        return SquareWaveStimulation(
            target_nodes=target_nodes,
            amplitude=config.get('amplitude', 1.0),
            frequency=config.get('frequency', 10.0),
            duty_cycle=config.get('duty_cycle', 0.5),
            start_time=config.get('start_time', 0.0),
            duration=config.get('duration', 5.0)
        )
    
    elif stim_type == 'sinusoidal':
        return SinusoidalStimulation(
            target_nodes=target_nodes,
            amplitude=config.get('amplitude', 1.0),
            frequency=config.get('frequency', 10.0),
            start_time=config.get('start_time', 0.0),
            duration=config.get('duration', 5.0)
        )
    
    else:
        return None


def compute_network_metrics(network, trajectory: np.ndarray) -> Dict[str, float]:
    """Compute comprehensive network metrics."""
    
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(len(trajectory), num_nodes, node_dim)
    
    # Compute pairwise correlations
    correlations = []
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            corr = np.corrcoef(traj_matrix[:, i, 0], traj_matrix[:, j, 0])[0, 1]
            if not np.isnan(corr):
                correlations.append(corr)
    
    metrics = {
        'mean_correlation': np.mean(correlations) if correlations else 0.0,
        'std_correlation': np.std(correlations) if correlations else 0.0,
        'global_variance': float(np.mean(np.var(traj_matrix, axis=1))),
        'network_coherence': float(np.mean([abs(c) for c in correlations])) if correlations else 0.0
    }
    
    return metrics


def add_network_noise(trajectory: np.ndarray, noise_level: float, 
                     seed: Optional[int] = None) -> np.ndarray:
    """Add noise to network trajectory."""
    if seed is not None:
        np.random.seed(seed)
    
    noise = np.random.normal(0, noise_level, trajectory.shape)
    return trajectory + noise


def create_static_analysis_plot(network, control_traj: np.ndarray, 
                              stim_traj: Optional[np.ndarray],
                              t: np.ndarray, stimulation,
                              save_path: str) -> None:
    """Create comprehensive static analysis plot."""
    
    import matplotlib.pyplot as plt
    import networkx as nx
    
    # Set up figure
    if stim_traj is not None:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{network.name} - Complete Analysis', fontsize=16, fontweight='bold')
    else:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'{network.name} - Network Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Network topology
    pos = nx.spring_layout(network.topology, seed=42)
    
    if stimulation:
        node_colors = ['red' if i in stimulation.target_nodes else 'lightblue' 
                      for i in range(network.num_nodes)]
    else:
        node_colors = 'lightblue'
    
    nx.draw(network.topology, pos, ax=ax1, node_color=node_colors,
           node_size=500, with_labels=True, font_weight='bold', font_size=10)
    ax1.set_title('Network Topology' + ('\\n(Red = Stimulation Targets)' if stimulation else ''))
    ax1.axis('off')
    
    # Plot 2: Synchronization evolution
    control_sync = network.compute_order_parameter(control_traj)
    ax2.plot(t, control_sync, 'b-', linewidth=2, label='Control', alpha=0.8)
    
    if stim_traj is not None:
        stim_sync = network.compute_order_parameter(stim_traj)
        ax2.plot(t, stim_sync, 'r-', linewidth=2, label='Stimulated', alpha=0.8)
        
        if stimulation:
            ax2.axvspan(stimulation.start_time, stimulation.end_time, 
                       alpha=0.2, color='orange', label='Stimulation')
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Order Parameter')
    ax2.set_title('Synchronization Evolution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # Plot 3: Activity heatmap
    activity_data = control_traj.reshape(len(t), network.num_nodes, network.node_dim)[:, :, 0].T
    
    im = ax3.imshow(activity_data, aspect='auto', cmap='viridis',
                   extent=[t[0], t[-1], 0, network.num_nodes-1])
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Node Index')
    ax3.set_title('Network Activity Heatmap')
    plt.colorbar(im, ax=ax3, shrink=0.8)
    
    # Plot 4: Stimulation comparison (if applicable)
    if stim_traj is not None and len(fig.axes) >= 4:
        difference = stim_sync - control_sync
        ax4.plot(t, difference, 'purple', linewidth=2)
        ax4.axhline(0, color='black', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Synchronization Difference')
        ax4.set_title('Stimulation Effect')
        ax4.grid(True, alpha=0.3)
        
        if stimulation:
            ax4.axvspan(stimulation.start_time, stimulation.end_time,
                       alpha=0.2, color='orange')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def load_experiment_config(config_path: str) -> Dict[str, Any]:
    """Load experiment configuration from JSON file."""
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config


# Default configurations for quick experiments
DEFAULT_CONFIGS = {
    'kuramoto_ring': {
        'network': {
            'num_nodes': 8,
            'coupling_strength': 0.6,
            'topology': 'ring'
        },
        'stimulation': {'type': 'none'},
        'simulation': {
            't_span': [0, 15],
            'dt': 0.05,
            'noise_level': 0.01
        },
        'visualization': {
            'create_interactive': True,
            'create_static': True,
            'export_gephi': True
        }
    },
    
    'seizure_demo': {
        'network': {
            'num_nodes': 6,
            'coupling_strength': 0.4,
            'topology': 'small_world',
            'k': 3,
            'p': 0.3
        },
        'stimulation': {
            'type': 'pulse',
            'target_nodes': [0],
            'amplitude': 2.0,
            'pulse_time': 8.0,
            'pulse_width': 1.5
        },
        'simulation': {
            't_span': [0, 20],
            'dt': 0.05,
            'noise_level': 0.01
        },
        'visualization': {
            'create_interactive': True,
            'create_static': True,
            'export_gephi': True
        }
    }
}


def get_default_config(network_type: str) -> Dict[str, Any]:
    """Get default configuration for network type."""
    
    if network_type in DEFAULT_CONFIGS:
        return DEFAULT_CONFIGS[network_type].copy()
    
    # Generic default
    return DEFAULT_CONFIGS['kuramoto_ring'].copy()