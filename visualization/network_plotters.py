"""
Network visualization functions for NetworkDynamics.

This module provides comprehensive plotting functions for network dynamics,
synchronization analysis, and stimulation effects.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
import seaborn as sns


def plot_network_topology(network, figsize: Tuple[int, int] = (12, 8),
                         node_colors: Optional[List] = None,
                         layout: str = 'spring',
                         save_path: Optional[str] = None) -> None:
    """
    Plot network topology with enhanced visualization.
    
    Args:
        network: NetworkSystem object
        figsize: Figure size
        node_colors: Colors for nodes
        layout: Layout algorithm ('spring', 'circular', 'kamada_kawai')
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Layout algorithms
    if layout == 'spring':
        pos = nx.spring_layout(network.topology, seed=42)
    elif layout == 'circular':
        pos = nx.circular_layout(network.topology)
    elif layout == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(network.topology)
    else:
        pos = nx.spring_layout(network.topology, seed=42)
    
    # Plot 1: Network topology
    ax1.set_title(f'{network.name}\nTopology', fontsize=14, fontweight='bold')
    
    # Draw edges
    nx.draw_networkx_edges(network.topology, pos, ax=ax1, 
                          edge_color='gray', width=2, alpha=0.6)
    
    # Draw nodes
    node_size = 800
    if node_colors is None:
        node_colors = 'lightblue'
    
    nx.draw_networkx_nodes(network.topology, pos, ax=ax1,
                          node_color=node_colors, node_size=node_size,
                          edgecolors='black', linewidths=2)
    
    # Draw labels
    nx.draw_networkx_labels(network.topology, pos, ax=ax1,
                           font_size=10, font_weight='bold')
    
    ax1.axis('off')
    
    # Plot 2: Network statistics
    ax2.set_title('Network Statistics', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # Calculate network metrics
    degree_sequence = [d for n, d in network.topology.degree()]
    avg_degree = np.mean(degree_sequence)
    clustering = nx.average_clustering(network.topology)
    
    try:
        path_length = nx.average_shortest_path_length(network.topology)
    except:
        path_length = "N/A (disconnected)"
    
    # Display statistics
    stats_text = f"""
Network Properties:
• Nodes: {network.num_nodes}
• Edges: {network.topology.number_of_edges()}
• Average Degree: {avg_degree:.2f}
• Clustering Coefficient: {clustering:.3f}
• Average Path Length: {path_length}
• Topology: {type(network.topology).__name__}

Model Properties:
• Node Dimension: {network.node_dim}D
• Total Dimension: {network.total_dim}D
• Coupling Strength: {network.coupling_strength}
• Description: {network.description}
    """
    
    ax2.text(0.1, 0.9, stats_text, transform=ax2.transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", 
             facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_network_dynamics(t: np.ndarray, trajectory: np.ndarray, network,
                         variables_to_plot: Optional[List[int]] = None,
                         node_subset: Optional[List[int]] = None,
                         figsize: Tuple[int, int] = (15, 10),
                         save_path: Optional[str] = None) -> None:
    """
    Plot network dynamics over time.
    
    Args:
        t: Time array
        trajectory: Network trajectory (time_points, total_dim)
        network: NetworkSystem object
        variables_to_plot: Which state variables to plot (default: all)
        node_subset: Which nodes to plot (default: all)
        figsize: Figure size
        save_path: Path to save figure
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Default to plotting all variables and nodes
    if variables_to_plot is None:
        variables_to_plot = list(range(node_dim))
    if node_subset is None:
        node_subset = list(range(min(num_nodes, 10)))  # Limit to 10 nodes for clarity
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Create subplots
    num_vars = len(variables_to_plot)
    fig, axes = plt.subplots(num_vars, 1, figsize=figsize, sharex=True)
    if num_vars == 1:
        axes = [axes]
    
    # Color palette for nodes
    colors = plt.cm.tab10(np.linspace(0, 1, len(node_subset)))
    
    # Plot each variable
    for var_idx, var in enumerate(variables_to_plot):
        ax = axes[var_idx]
        
        for node_idx, color in zip(node_subset, colors):
            node_data = traj_matrix[:, node_idx, var]
            ax.plot(t, node_data, color=color, alpha=0.7, linewidth=1.5,
                   label=f'Node {node_idx}')
        
        ax.set_ylabel(f'Variable {var}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        if var_idx == 0:
            ax.set_title(f'{network.name} - Network Dynamics', 
                        fontsize=14, fontweight='bold')
    
    axes[-1].set_xlabel('Time', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_synchronization_analysis(t: np.ndarray, trajectory: np.ndarray, network,
                                stimulation_times: Optional[List[float]] = None,
                                figsize: Tuple[int, int] = (15, 10),
                                save_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Plot comprehensive synchronization analysis.
    
    Args:
        t: Time array
        trajectory: Network trajectory
        network: NetworkSystem object
        stimulation_times: Times when stimulation was applied
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Dictionary of computed synchronization metrics
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.3, wspace=0.3)
    
    # Plot 1: Order parameter (if applicable)
    ax1 = fig.add_subplot(gs[0, 0])
    
    if hasattr(network, 'compute_order_parameter'):
        order_param = network.compute_order_parameter(trajectory)
        ax1.plot(t, order_param, 'b-', linewidth=2)
        ax1.set_ylabel('Order Parameter', fontsize=12)
        ax1.set_title('Global Synchronization', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Mark stimulation times
        if stimulation_times:
            for stim_time in stimulation_times:
                ax1.axvline(stim_time, color='red', linestyle='--', alpha=0.7)
    
    # Plot 2: Phase dynamics (for phase oscillators)
    ax2 = fig.add_subplot(gs[0, 1])
    
    if node_dim >= 2:  # Assume phase-like dynamics
        phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
        
        # Plot phases modulo 2π
        for i in range(min(num_nodes, 8)):  # Limit for clarity
            ax2.plot(t, np.unwrap(phases[:, i]), alpha=0.7, linewidth=1.5, 
                    label=f'Node {i}')
        
        ax2.set_ylabel('Phase (rad)', fontsize=12)
        ax2.set_title('Phase Evolution', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot 3: Pairwise correlation matrix
    ax3 = fig.add_subplot(gs[1, :])
    
    # Compute correlation matrix
    correlation_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            corr = np.corrcoef(traj_matrix[:, i, 0], traj_matrix[:, j, 0])[0, 1]
            correlation_matrix[i, j] = corr if not np.isnan(corr) else 0
    
    # Plot correlation heatmap
    im = ax3.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    ax3.set_title('Pairwise Correlation Matrix', fontweight='bold')
    ax3.set_xlabel('Node Index')
    ax3.set_ylabel('Node Index')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax3)
    cbar.set_label('Correlation Coefficient', fontsize=12)
    
    # Plot 4: Network activity heatmap
    ax4 = fig.add_subplot(gs[2, :])
    
    # Create activity heatmap (first variable only)
    activity_data = traj_matrix[:, :, 0].T  # (nodes, time)
    
    im2 = ax4.imshow(activity_data, aspect='auto', cmap='viridis',
                     extent=[t[0], t[-1], 0, num_nodes-1])
    ax4.set_xlabel('Time', fontsize=12)
    ax4.set_ylabel('Node Index', fontsize=12)
    ax4.set_title('Network Activity Heatmap', fontweight='bold')
    
    # Add colorbar
    cbar2 = plt.colorbar(im2, ax=ax4)
    cbar2.set_label('Activity Level', fontsize=12)
    
    # Mark stimulation times
    if stimulation_times:
        for stim_time in stimulation_times:
            ax4.axvline(stim_time, color='red', linestyle='--', alpha=0.8, linewidth=2)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # Compute and return synchronization metrics
    sync_metrics = {
        'mean_correlation': np.mean(correlation_matrix[np.triu_indices(num_nodes, k=1)]),
        'std_correlation': np.std(correlation_matrix[np.triu_indices(num_nodes, k=1)]),
        'global_variance': np.mean(np.var(traj_matrix[:, :, 0], axis=1))
    }
    
    if hasattr(network, 'compute_order_parameter'):
        sync_metrics['mean_order_parameter'] = np.mean(order_param)
        sync_metrics['final_order_parameter'] = order_param[-1]
    
    return sync_metrics


def plot_stimulation_response(t: np.ndarray, trajectory_control: np.ndarray,
                            trajectory_stimulated: np.ndarray, network,
                            stimulation_protocol,
                            figsize: Tuple[int, int] = (16, 10),
                            save_path: Optional[str] = None) -> None:
    """
    Compare network dynamics with and without stimulation.
    
    Args:
        t: Time array
        trajectory_control: Trajectory without stimulation
        trajectory_stimulated: Trajectory with stimulation
        network: NetworkSystem object
        stimulation_protocol: Applied stimulation protocol
        figsize: Figure size
        save_path: Path to save figure
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Reshape trajectories
    traj_ctrl = trajectory_control.reshape(len(t), num_nodes, node_dim)
    traj_stim = trajectory_stimulated.reshape(len(t), num_nodes, node_dim)
    
    # Create comprehensive comparison plot
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], hspace=0.4, wspace=0.3)
    
    # Plot 1: Order parameter comparison
    ax1 = fig.add_subplot(gs[0, 0])
    
    if hasattr(network, 'compute_order_parameter'):
        order_ctrl = network.compute_order_parameter(trajectory_control)
        order_stim = network.compute_order_parameter(trajectory_stimulated)
        
        ax1.plot(t, order_ctrl, 'b-', linewidth=2, label='Control')
        ax1.plot(t, order_stim, 'r-', linewidth=2, label='Stimulated')
        ax1.axvline(stimulation_protocol.start_time, color='orange', 
                   linestyle='--', alpha=0.7, label='Stim Start')
        if stimulation_protocol.duration:
            ax1.axvline(stimulation_protocol.end_time, color='orange', 
                       linestyle=':', alpha=0.7, label='Stim End')
        
        ax1.set_ylabel('Order Parameter')
        ax1.set_title('Synchronization Response', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Plot 2: Stimulation signal
    ax2 = fig.add_subplot(gs[0, 1])
    
    # Generate stimulation signal for visualization
    stim_signal = []
    target_node = stimulation_protocol.target_nodes[0] if stimulation_protocol.target_nodes else 0
    dummy_state = np.zeros(node_dim)
    
    for time_point in t:
        stim_input = stimulation_protocol(time_point, target_node, dummy_state)
        stim_signal.append(stim_input[stimulation_protocol.target_variable] 
                          if hasattr(stimulation_protocol, 'target_variable') else stim_input[0])
    
    ax2.plot(t, stim_signal, 'orange', linewidth=2)
    ax2.set_ylabel('Stimulation Amplitude')
    ax2.set_title(f'Stimulation Protocol\n{stimulation_protocol.__class__.__name__}', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Node activity comparison (control)
    ax3 = fig.add_subplot(gs[1, 0])
    
    activity_ctrl = traj_ctrl[:, :, 0].T
    im1 = ax3.imshow(activity_ctrl, aspect='auto', cmap='viridis',
                     extent=[t[0], t[-1], 0, num_nodes-1])
    ax3.set_ylabel('Node Index')
    ax3.set_title('Control Network Activity', fontweight='bold')
    plt.colorbar(im1, ax=ax3, shrink=0.8)
    
    # Plot 4: Node activity comparison (stimulated)
    ax4 = fig.add_subplot(gs[1, 1])
    
    activity_stim = traj_stim[:, :, 0].T
    im2 = ax4.imshow(activity_stim, aspect='auto', cmap='viridis',
                     extent=[t[0], t[-1], 0, num_nodes-1])
    ax4.set_ylabel('Node Index')
    ax4.set_title('Stimulated Network Activity', fontweight='bold')
    plt.colorbar(im2, ax=ax4, shrink=0.8)
    
    # Mark stimulation on both heatmaps
    for ax in [ax3, ax4]:
        ax.axvline(stimulation_protocol.start_time, color='red', linestyle='--', alpha=0.8)
        if stimulation_protocol.duration:
            ax.axvline(stimulation_protocol.end_time, color='red', linestyle=':', alpha=0.8)
    
    # Plot 5: Difference in activity
    ax5 = fig.add_subplot(gs[2, :])
    
    activity_diff = activity_stim - activity_ctrl
    im3 = ax5.imshow(activity_diff, aspect='auto', cmap='RdBu_r',
                     extent=[t[0], t[-1], 0, num_nodes-1],
                     vmin=-np.max(np.abs(activity_diff)), 
                     vmax=np.max(np.abs(activity_diff)))
    ax5.set_xlabel('Time')
    ax5.set_ylabel('Node Index')
    ax5.set_title('Stimulation Effect (Stimulated - Control)', fontweight='bold')
    plt.colorbar(im3, ax=ax5, shrink=0.8, label='Activity Difference')
    
    # Mark stimulation
    ax5.axvline(stimulation_protocol.start_time, color='black', linestyle='--', alpha=0.8)
    if stimulation_protocol.duration:
        ax5.axvline(stimulation_protocol.end_time, color='black', linestyle=':', alpha=0.8)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_network_animation(t: np.ndarray, trajectory: np.ndarray, network,
                           variable_idx: int = 0,
                           interval: int = 50,
                           save_path: Optional[str] = None) -> animation.FuncAnimation:
    """
    Create animated visualization of network dynamics.
    
    Args:
        t: Time array
        trajectory: Network trajectory
        network: NetworkSystem object
        variable_idx: Which state variable to animate
        interval: Animation interval in milliseconds
        save_path: Path to save animation (e.g., 'animation.mp4')
        
    Returns:
        FuncAnimation object
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Get network layout
    pos = nx.spring_layout(network.topology, seed=42)
    node_positions = np.array([pos[i] for i in range(num_nodes)])
    
    # Initialize plot elements
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Draw edges (static)
    nx.draw_networkx_edges(network.topology, pos, ax=ax, 
                          edge_color='gray', width=1, alpha=0.5)
    
    # Initialize node artists
    node_artists = []
    node_labels = []
    
    # Color normalization
    all_values = traj_matrix[:, :, variable_idx]
    vmin, vmax = np.min(all_values), np.max(all_values)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    
    for i in range(num_nodes):
        x, y = node_positions[i]
        
        # Create node circle
        circle = Circle((x, y), 0.1, facecolor='blue', edgecolor='black', linewidth=2)
        node_artists.append(circle)
        ax.add_patch(circle)
        
        # Create node label
        label = ax.text(x, y, str(i), ha='center', va='center', 
                       fontsize=10, fontweight='bold', color='white')
        node_labels.append(label)
    
    # Title and colorbar
    title = ax.text(0, 1.3, f'{network.name} - Variable {variable_idx}', 
                   ha='center', va='center', fontsize=16, fontweight='bold',
                   transform=ax.transAxes)
    
    time_text = ax.text(0, -0.1, f'Time: {t[0]:.2f}', ha='center', va='center',
                       fontsize=12, transform=ax.transAxes)
    
    # Create colorbar
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label(f'Variable {variable_idx} Value', fontsize=12)
    
    def animate(frame):
        """Animation function."""
        time_idx = frame % len(t)
        current_time = t[time_idx]
        
        # Update node colors based on current values
        for i, circle in enumerate(node_artists):
            value = traj_matrix[time_idx, i, variable_idx]
            color_intensity = norm(value)
            circle.set_facecolor(plt.cm.viridis(color_intensity))
        
        # Update time display
        time_text.set_text(f'Time: {current_time:.2f}')
        
        return node_artists + [time_text]
    
    # Create animation
    anim = animation.FuncAnimation(fig, animate, frames=len(t),
                                  interval=interval, blit=True, repeat=True)
    
    if save_path:
        if save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=1000//interval)
        elif save_path.endswith('.mp4'):
            anim.save(save_path, writer='ffmpeg', fps=1000//interval)
        else:
            print(f"Warning: Unknown animation format for {save_path}")
    
    plt.show()
    return anim


def plot_phase_space_network(trajectory: np.ndarray, network,
                           time_window: Optional[Tuple[float, float]] = None,
                           figsize: Tuple[int, int] = (12, 10),
                           save_path: Optional[str] = None) -> None:
    """
    Plot phase space representation for network nodes.
    
    Args:
        trajectory: Network trajectory
        network: NetworkSystem object
        time_window: Time window to plot (start, end) or None for all
        figsize: Figure size
        save_path: Path to save figure
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    if node_dim < 2:
        print("Phase space plot requires at least 2D node dynamics")
        return
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(trajectory.shape[0], num_nodes, node_dim)
    
    # Time window selection
    if time_window is not None:
        start_idx = int(time_window[0] * trajectory.shape[0] / (trajectory.shape[0] - 1))
        end_idx = int(time_window[1] * trajectory.shape[0] / (trajectory.shape[0] - 1))
        traj_matrix = traj_matrix[start_idx:end_idx]
    
    # Create subplot grid
    cols = int(np.ceil(np.sqrt(num_nodes)))
    rows = int(np.ceil(num_nodes / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if num_nodes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Plot phase space for each node
    for i in range(num_nodes):
        ax = axes[i]
        
        # Plot trajectory in phase space (variables 0 and 1)
        x_data = traj_matrix[:, i, 0]
        y_data = traj_matrix[:, i, 1]
        
        ax.plot(x_data, y_data, alpha=0.7, linewidth=1.5)
        ax.plot(x_data[0], y_data[0], 'go', markersize=8, label='Start')
        ax.plot(x_data[-1], y_data[-1], 'ro', markersize=8, label='End')
        
        ax.set_xlabel(f'Variable 0')
        ax.set_ylabel(f'Variable 1')
        ax.set_title(f'Node {i} Phase Space')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Hide empty subplots
    for i in range(num_nodes, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(f'{network.name} - Phase Space Analysis', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_connectivity_analysis(network, trajectory: np.ndarray,
                             method: str = 'correlation',
                             figsize: Tuple[int, int] = (12, 8),
                             save_path: Optional[str] = None) -> np.ndarray:
    """
    Analyze and plot functional connectivity in the network.
    
    Args:
        network: NetworkSystem object
        trajectory: Network trajectory
        method: Connectivity method ('correlation', 'mutual_info', 'phase_locking')
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Connectivity matrix
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    
    # Reshape trajectory
    traj_matrix = trajectory.reshape(trajectory.shape[0], num_nodes, node_dim)
    
    # Compute connectivity matrix
    connectivity_matrix = np.zeros((num_nodes, num_nodes))
    
    if method == 'correlation':
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    corr = np.corrcoef(traj_matrix[:, i, 0], traj_matrix[:, j, 0])[0, 1]
                    connectivity_matrix[i, j] = corr if not np.isnan(corr) else 0
                else:
                    connectivity_matrix[i, j] = 1.0
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Connectivity matrix
    im = ax1.imshow(connectivity_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    ax1.set_title(f'Functional Connectivity\n({method})', fontweight='bold')
    ax1.set_xlabel('Node Index')
    ax1.set_ylabel('Node Index')
    plt.colorbar(im, ax=ax1, shrink=0.8)
    
    # Plot 2: Network with connectivity
    pos = nx.spring_layout(network.topology, seed=42)
    
    # Draw structural edges (gray)
    nx.draw_networkx_edges(network.topology, pos, ax=ax2,
                          edge_color='lightgray', width=1, alpha=0.5,
                          style='dashed')
    
    # Draw functional connectivity edges (colored by strength)
    for i in range(num_nodes):
        for j in range(i+1, num_nodes):
            if abs(connectivity_matrix[i, j]) > 0.3:  # Threshold for visualization
                color = 'red' if connectivity_matrix[i, j] > 0 else 'blue'
                width = abs(connectivity_matrix[i, j]) * 5
                
                x_coords = [pos[i][0], pos[j][0]]
                y_coords = [pos[i][1], pos[j][1]]
                ax2.plot(x_coords, y_coords, color=color, linewidth=width, alpha=0.7)
    
    # Draw nodes
    nx.draw_networkx_nodes(network.topology, pos, ax=ax2,
                          node_color='lightblue', node_size=500,
                          edgecolors='black', linewidths=2)
    
    nx.draw_networkx_labels(network.topology, pos, ax=ax2,
                           font_size=10, font_weight='bold')
    
    ax2.set_title('Structural vs Functional Connectivity', fontweight='bold')
    ax2.axis('off')
    
    # Add legend
    ax2.text(0.02, 0.98, 'Red: Positive correlation\nBlue: Negative correlation\nGray: Structural connections',
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return connectivity_matrix