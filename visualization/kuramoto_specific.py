"""
Kuramoto-Specific Visualization Tools

This module provides specialized visualization functions for Kuramoto oscillator
networks, including phase plots, unit circle representations, and synchronization videos.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import Dict, List, Tuple, Optional, Any
import networkx as nx


def plot_kuramoto_phase_analysis(network, trajectory: np.ndarray, t: np.ndarray,
                                stimulation=None, save_path: str = "kuramoto_phase_analysis.png"):
    """
    Create comprehensive phase analysis for Kuramoto networks.
    
    Args:
        network: Kuramoto NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        stimulation: Optional stimulation protocol
        save_path: Path to save figure
    """
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Extract phases
    phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
    
    # Create comprehensive phase plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'🌀 {network.name}: Phase Analysis', fontsize=16, fontweight='bold')
    
    # Colors for nodes
    colors = plt.cm.tab10(np.linspace(0, 1, num_nodes))
    
    # Plot 1: Phase evolution over time
    for i in range(num_nodes):
        label_text = f'Node {i}'
        if stimulation and i in stimulation.target_nodes:
            label_text += ' (Target)'
            linewidth = 3
            alpha = 1.0
        else:
            linewidth = 2
            alpha = 0.8
        
        ax1.plot(t, np.unwrap(phases[:, i]), color=colors[i], 
                linewidth=linewidth, alpha=alpha, label=label_text)
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Phase (radians)')
    ax1.set_title('Phase Evolution Over Time')
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    if stimulation:
        ax1.axvspan(stimulation.start_time, stimulation.end_time, 
                   alpha=0.2, color='orange', label='Stimulation')
    
    # Plot 2: Order parameter evolution
    order_param = network.compute_order_parameter(trajectory)
    ax2.plot(t, order_param, linewidth=3, color='#FF6B6B')
    ax2.fill_between(t, 0, order_param, alpha=0.3, color='#FF6B6B')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Order Parameter')
    ax2.set_title('Synchronization Level')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    if stimulation:
        ax2.axvspan(stimulation.start_time, stimulation.end_time,
                   alpha=0.2, color='orange')
    
    # Plot 3: Final phase distribution on unit circle
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax3.plot(np.cos(theta_circle), np.sin(theta_circle), 'k--', alpha=0.5, linewidth=1)
    
    final_state = traj_matrix[-1, :, :]
    for i in range(num_nodes):
        # Normalize to unit circle
        magnitude = np.sqrt(final_state[i, 0]**2 + final_state[i, 1]**2)
        x = final_state[i, 0] / magnitude
        y = final_state[i, 1] / magnitude
        
        if stimulation and i in stimulation.target_nodes:
            marker_size = 12
            edge_color = 'red'
            edge_width = 3
        else:
            marker_size = 10
            edge_color = 'black'
            edge_width = 2
        
        ax3.plot(x, y, 'o', color=colors[i], markersize=marker_size, 
                alpha=0.8, markeredgecolor=edge_color, markeredgewidth=edge_width)
        ax3.text(x*1.15, y*1.15, str(i), ha='center', va='center', 
                fontweight='bold', fontsize=10)
    
    ax3.set_xlim(-1.3, 1.3)
    ax3.set_ylim(-1.3, 1.3)
    ax3.set_aspect('equal')
    ax3.set_xlabel('cos(θ)')
    ax3.set_ylabel('sin(θ)')
    ax3.set_title('Final Phase Distribution (Unit Circle)')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Phase coherence over time
    mean_phases = np.angle(np.mean(np.exp(1j * phases), axis=1))
    
    for i in range(num_nodes):
        phase_diff = phases[:, i] - mean_phases
        # Wrap to [-π, π]
        phase_diff = np.angle(np.exp(1j * phase_diff))
        
        if stimulation and i in stimulation.target_nodes:
            linewidth = 3
            alpha = 1.0
        else:
            linewidth = 1.5
            alpha = 0.7
        
        ax4.plot(t, phase_diff, color=colors[i], linewidth=linewidth, alpha=alpha)
    
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Phase Difference from Mean (rad)')
    ax4.set_title('Individual Phase Coherence')
    ax4.axhline(0, color='black', linestyle='-', alpha=0.5)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Created Kuramoto phase analysis: {save_path}")
    return save_path


def create_kuramoto_synchronization_video(network, trajectory: np.ndarray, t: np.ndarray,
                                        stimulation=None, save_path: str = "kuramoto_sync_video.mp4",
                                        fps: int = 15) -> str:
    """
    Create stunning video of Kuramoto synchronization evolution.
    
    Shows oscillators on unit circle with real-time synchronization tracking.
    Perfect for presentations and understanding phase dynamics.
    
    Args:
        network: Kuramoto NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        stimulation: Optional stimulation protocol
        save_path: Path to save video
        fps: Frames per second
        
    Returns:
        Path to saved video file
    """
    print(f"🎬 Creating Kuramoto synchronization video...")
    
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Extract phases
    phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
    order_param = network.compute_order_parameter(trajectory)
    
    # Set up figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'🌀 {network.name}: Synchronization Evolution', 
                fontsize=16, fontweight='bold')
    
    # Colors
    colors = plt.cm.tab10(np.linspace(0, 1, num_nodes))
    
    # Setup unit circle (top left)
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.2, 1.2)
    ax1.set_aspect('equal')
    ax1.set_title('Phase Oscillators (Unit Circle)')
    ax1.grid(True, alpha=0.3)
    
    # Draw unit circle
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax1.plot(np.cos(theta_circle), np.sin(theta_circle), 'k--', alpha=0.5, linewidth=2)
    
    # Initialize oscillators
    oscillators = []
    trails = []
    
    for i in range(num_nodes):
        if stimulation and i in stimulation.target_nodes:
            color = 'red'
            size = 12
            edge_width = 3
        else:
            color = colors[i]
            size = 10
            edge_width = 2
        
        # Oscillator dot
        osc, = ax1.plot([], [], 'o', color=color, markersize=size,
                       markeredgecolor='black', markeredgewidth=edge_width, alpha=0.9)
        oscillators.append(osc)
        
        # Phase trail
        trail, = ax1.plot([], [], '-', color=color, alpha=0.3, linewidth=1)
        trails.append(trail)
        
        # Node label
        ax1.text(1.25, 1.0 - i*0.2, f'Node {i}', color=color, 
                fontsize=10, fontweight='bold')
    
    # Mean phase vector
    mean_vector, = ax1.plot([], [], 'k-', linewidth=4, alpha=0.8)
    
    # Setup synchronization plot (top right)
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Order Parameter')
    ax2.set_title('Synchronization Level')
    ax2.grid(True, alpha=0.3)
    
    sync_line, = ax2.plot([], [], linewidth=3, color='#FF6B6B')
    sync_fill = ax2.fill_between([], [], 0, alpha=0.3, color='#FF6B6B')
    current_time_line = ax2.axvline(t[0], color='orange', linestyle='--', linewidth=2)
    
    if stimulation:
        ax2.axvspan(stimulation.start_time, stimulation.end_time,
                   alpha=0.2, color='orange', label='Stimulation')
        ax2.legend()
    
    # Setup network topology (bottom left)
    pos = nx.circular_layout(network.topology)  # Circular layout for ring
    
    ax3.set_xlim(-1.2, 1.2)
    ax3.set_ylim(-1.2, 1.2)
    ax3.set_aspect('equal')
    ax3.set_title('Network Topology')
    ax3.axis('off')
    
    # Draw network structure
    nx.draw_networkx_edges(network.topology, pos, ax=ax3, 
                          edge_color='gray', width=2, alpha=0.6)
    
    # Network nodes (will be colored by phase)
    network_nodes = []
    for i in range(num_nodes):
        x, y = pos[i]
        circle = plt.Circle((x, y), 0.08, facecolor=colors[i], 
                           edgecolor='black', linewidth=2)
        network_nodes.append(circle)
        ax3.add_patch(circle)
        ax3.text(x, y, str(i), ha='center', va='center', 
                fontweight='bold', fontsize=10, color='white')
    
    # Setup phase differences (bottom right)
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(-np.pi, np.pi)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Phase Relative to Mean (rad)')
    ax4.set_title('Phase Coherence Evolution')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(0, color='black', linestyle='-', alpha=0.5)
    
    # Phase difference lines
    phase_diff_lines = []
    for i in range(num_nodes):
        line, = ax4.plot([], [], color=colors[i], alpha=0.7, linewidth=1.5)
        phase_diff_lines.append(line)
    
    # Global info
    info_text = fig.text(0.02, 0.95, '', fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9))
    
    # Trail storage
    trail_length = 20
    trail_data = {i: {'x': [], 'y': []} for i in range(num_nodes)}
    
    def animate(frame):
        """Animation function."""
        time_idx = frame
        current_time = t[time_idx]
        current_phases = phases[time_idx, :]
        
        # Mean phase vector (order parameter)
        mean_complex = np.mean(np.exp(1j * current_phases))
        mean_magnitude = abs(mean_complex)
        mean_phase = np.angle(mean_complex)
        
        # Update oscillators on unit circle
        for i in range(num_nodes):
            # Oscillator position
            x = np.cos(current_phases[i])
            y = np.sin(current_phases[i])
            oscillators[i].set_data([x], [y])
            
            # Update trails
            trail_data[i]['x'].append(x)
            trail_data[i]['y'].append(y)
            if len(trail_data[i]['x']) > trail_length:
                trail_data[i]['x'].pop(0)
                trail_data[i]['y'].pop(0)
            
            trails[i].set_data(trail_data[i]['x'], trail_data[i]['y'])
            
            # Update network topology colors (based on phase)
            hue = (current_phases[i] + np.pi) / (2 * np.pi)
            color = plt.cm.hsv(hue)
            network_nodes[i].set_facecolor(color)
        
        # Update mean vector
        mean_vector.set_data([0, mean_magnitude * np.cos(mean_phase)], 
                           [0, mean_magnitude * np.sin(mean_phase)])
        
        # Update synchronization plot
        sync_line.set_data(t[:time_idx+1], order_param[:time_idx+1])
        current_time_line.set_xdata([current_time, current_time])
        
        # Update fill_between manually
        ax2.collections.clear()  # Remove old fill
        ax2.fill_between(t[:time_idx+1], 0, order_param[:time_idx+1], 
                        alpha=0.3, color='#FF6B6B')
        
        # Update phase differences
        mean_phase_at_time = np.angle(np.mean(np.exp(1j * current_phases)))
        for i in range(num_nodes):
            phase_diff = phases[:time_idx+1, i] - mean_phase_at_time
            phase_diff = np.angle(np.exp(1j * phase_diff))  # Wrap to [-π, π]
            phase_diff_lines[i].set_data(t[:time_idx+1], phase_diff)
        
        # Update info text
        stim_status = ''
        if stimulation:
            if stimulation.is_active(current_time):
                stim_status = '⚡ STIMULATION ACTIVE'
            else:
                stim_status = '🔵 NO STIMULATION'
        
        info_text.set_text(
            f'Time: {current_time:.1f}s | Order Parameter: {order_param[time_idx]:.3f}\\n'
            f'{stim_status} | Mean Phase: {mean_phase:.2f} rad'
        )
        
        return (oscillators + trails + [mean_vector, sync_line, current_time_line] + 
               phase_diff_lines + [info_text])
    
    # Create animation
    print(f"  Creating animation with {len(t)} frames...")
    anim = animation.FuncAnimation(fig, animate, frames=len(t),
                                  interval=1000//fps, blit=False, repeat=True)
    
    # Save video
    print(f"  Saving video...")
    try:
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(fps=fps, metadata={'artist': 'NetworkDynamics'})
            anim.save(save_path, writer=writer, dpi=120)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=fps)
        
        print(f"✅ Created Kuramoto video: {save_path}")
        
    except Exception as e:
        print(f"❌ Video creation failed: {e}")
        print("   Trying GIF format instead...")
        
        gif_path = save_path.rsplit('.', 1)[0] + '.gif'
        anim.save(gif_path, writer='pillow', fps=max(5, fps//2))
        print(f"✅ Created GIF: {gif_path}")
        save_path = gif_path
    
    plt.close(fig)
    return save_path


def plot_kuramoto_unit_circle(network, trajectory: np.ndarray, t: np.ndarray,
                            time_indices: Optional[List[int]] = None,
                            save_path: str = "kuramoto_unit_circle.png"):
    """
    Plot Kuramoto oscillators on unit circle at multiple time points.
    
    Args:
        network: Kuramoto NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        time_indices: Time indices to plot (default: beginning, middle, end)
        save_path: Path to save figure
    """
    if time_indices is None:
        time_indices = [0, len(t)//3, 2*len(t)//3, -1]
    
    num_plots = len(time_indices)
    cols = min(4, num_plots)
    rows = (num_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    if num_plots == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    fig.suptitle(f'🌀 {network.name}: Phase Evolution on Unit Circle', 
                fontsize=14, fontweight='bold')
    
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_nodes))
    theta_circle = np.linspace(0, 2*np.pi, 100)
    
    for plot_idx, time_idx in enumerate(time_indices):
        ax = axes[plot_idx]
        
        # Draw unit circle
        ax.plot(np.cos(theta_circle), np.sin(theta_circle), 'k--', alpha=0.5, linewidth=1)
        
        # Plot oscillators at this time
        state = traj_matrix[time_idx, :, :]
        
        for i in range(num_nodes):
            # Normalize to unit circle
            magnitude = np.sqrt(state[i, 0]**2 + state[i, 1]**2)
            x = state[i, 0] / magnitude
            y = state[i, 1] / magnitude
            
            ax.plot(x, y, 'o', color=colors[i], markersize=10, alpha=0.8,
                   markeredgecolor='black', markeredgewidth=2)
            ax.text(x*1.15, y*1.15, str(i), ha='center', va='center',
                   fontweight='bold', fontsize=8)
        
        # Plot mean phase vector (order parameter)
        mean_complex = np.mean(np.exp(1j * np.arctan2(state[:, 1], state[:, 0])))
        mean_mag = abs(mean_complex)
        mean_phase = np.angle(mean_complex)
        
        ax.arrow(0, 0, mean_mag * np.cos(mean_phase), mean_mag * np.sin(mean_phase),
                head_width=0.05, head_length=0.05, fc='red', ec='red', linewidth=3)
        
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect('equal')
        ax.set_title(f'Time: {t[time_idx]:.1f}s\\nOrder: {mean_mag:.3f}')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(num_plots, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Created unit circle plot: {save_path}")
    return save_path


def create_kuramoto_presentation_video(network, trajectory: np.ndarray, t: np.ndarray,
                                     stimulation=None, save_path: str = "kuramoto_presentation.mp4") -> str:
    """
    Create presentation-quality Kuramoto synchronization video.
    
    Optimized for conference talks and demonstrations with clean styling
    and clear visual progression.
    """
    print(f"🎭 Creating presentation-quality Kuramoto video...")
    
    # Use the main function with presentation styling
    plt.style.use('seaborn-v0_8-talk')  # Better for presentations
    
    return create_kuramoto_synchronization_video(
        network, trajectory, t, stimulation, save_path, fps=20
    )


# Quick convenience functions
def quick_kuramoto_phase_plot(network, trajectory, t, stimulation=None):
    """Quick phase analysis for Kuramoto networks."""
    return plot_kuramoto_phase_analysis(network, trajectory, t, stimulation)


def quick_kuramoto_video(network, trajectory, t, stimulation=None):
    """Quick synchronization video for Kuramoto networks.""" 
    return create_kuramoto_synchronization_video(network, trajectory, t, stimulation)