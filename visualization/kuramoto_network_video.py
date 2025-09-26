"""
Enhanced Kuramoto Network Visualization with Phase Indicators

This module creates stunning videos showing the network topology with
rotating phase indicators inside each node - perfect for understanding
synchronization dynamics in seizure research.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyBboxPatch
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any
import colorsys


def create_kuramoto_network_video(network, trajectory: np.ndarray, t: np.ndarray,
                                stimulation=None, save_path: str = "kuramoto_network_evolution.mp4",
                                fps: int = 20, style: str = "scientific") -> str:
    """
    Create stunning video of Kuramoto network with phase indicators in nodes.
    
    Shows the actual network topology with each node as a circle containing
    a rotating "hand" indicating the oscillator phase. Perfect for presentations!
    
    Args:
        network: Kuramoto NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        stimulation: Optional stimulation protocol
        save_path: Path to save video
        fps: Frames per second
        style: Visual style ('scientific', 'presentation', 'dark')
        
    Returns:
        Path to saved video file
    """
    print(f"🎬 Creating enhanced Kuramoto network video...")
    print(f"   Style: {style}")
    print(f"   Network: {network.num_nodes} nodes, {network.topology.number_of_edges()} edges")
    
    # Setup style
    if style == "presentation":
        plt.style.use('seaborn-v0_8-talk')
        bg_color = '#f8f9fa'
        text_color = '#2E86AB'
        node_base_color = '#E8F4FD'
    elif style == "dark":
        plt.style.use('dark_background')
        bg_color = '#0d1117'
        text_color = 'white'
        node_base_color = '#21262d'
    else:  # scientific
        plt.style.use('default')
        bg_color = 'white'
        text_color = 'black'
        node_base_color = '#f0f8ff'
    
    # Prepare data
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    
    # Extract phases
    phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
    order_param = network.compute_order_parameter(trajectory)
    
    # Create figure layout
    fig = plt.figure(figsize=(16, 10), facecolor=bg_color)
    gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], width_ratios=[2, 1, 1], 
                         hspace=0.3, wspace=0.3)
    
    # Main network plot (left, spans 2 rows)
    ax_network = fig.add_subplot(gs[:, 0])
    ax_network.set_facecolor(bg_color)
    
    # Synchronization plot (top right)
    ax_sync = fig.add_subplot(gs[0, 1])
    ax_sync.set_facecolor(bg_color)
    
    # Order parameter plot (top far right)
    ax_order = fig.add_subplot(gs[0, 2])
    ax_order.set_facecolor(bg_color)
    
    # Phase coherence plot (bottom right, spans 2 columns)
    ax_coherence = fig.add_subplot(gs[1, 1:])
    ax_coherence.set_facecolor(bg_color)
    
    # Generate network layout
    if network.topology.number_of_edges() == num_nodes:  # Ring network
        pos = nx.circular_layout(network.topology, scale=2)
    else:
        pos = nx.spring_layout(network.topology, seed=42, k=1, iterations=50, scale=2)
    
    print(f"   Layout: {len(pos)} node positions generated")
    
    # Setup network visualization
    ax_network.set_xlim(-3, 3)
    ax_network.set_ylim(-3, 3)
    ax_network.set_aspect('equal')
    ax_network.set_title('🧠 Network Topology with Phase Dynamics', 
                        fontsize=14, fontweight='bold', color=text_color, pad=20)
    ax_network.axis('off')
    
    # Draw network edges (static)
    nx.draw_networkx_edges(network.topology, pos, ax=ax_network,
                          edge_color='gray', width=3, alpha=0.6)
    
    # Initialize network elements
    node_circles = []
    phase_hands = []
    node_labels = []
    sync_indicators = []
    
    for i in range(num_nodes):
        x, y = pos[i]
        
        # Base node circle
        if stimulation and i in stimulation.target_nodes:
            node_color = '#FFE5E5'  # Light red for targets
            edge_color = 'red'
            edge_width = 4
        else:
            node_color = node_base_color
            edge_color = 'black'
            edge_width = 2
        
        circle = Circle((x, y), 0.3, facecolor=node_color, edgecolor=edge_color, 
                       linewidth=edge_width, alpha=0.9)
        node_circles.append(circle)
        ax_network.add_patch(circle)
        
        # Phase hand (line from center showing phase direction)
        hand, = ax_network.plot([], [], 'k-', linewidth=4, alpha=0.8)
        phase_hands.append(hand)
        
        # Node label
        label = ax_network.text(x, y-0.5, f'Node {i}', ha='center', va='center',
                              fontsize=10, fontweight='bold', color=text_color)
        node_labels.append(label)
        
        # Synchronization indicator (small circle around node)
        sync_circle = Circle((x, y), 0.35, fill=False, edgecolor='blue', 
                           linewidth=0, alpha=0)
        sync_indicators.append(sync_circle)
        ax_network.add_patch(sync_circle)
    
    # Setup synchronization plot
    ax_sync.set_xlim(t[0], t[-1])
    ax_sync.set_ylim(0, 1)
    ax_sync.set_xlabel('Time (s)', color=text_color)
    ax_sync.set_ylabel('Order Parameter', color=text_color)
    ax_sync.set_title('Synchronization', fontweight='bold', color=text_color)
    ax_sync.tick_params(colors=text_color)
    ax_sync.grid(True, alpha=0.3)
    
    sync_line, = ax_sync.plot([], [], linewidth=3, color='#FF6B6B')
    sync_marker, = ax_sync.plot([], [], 'o', color='orange', markersize=8)
    current_time_line = ax_sync.axvline(t[0], color='orange', linestyle='--', linewidth=2, alpha=0.8)
    
    if stimulation:
        ax_sync.axvspan(stimulation.start_time, stimulation.end_time,
                       alpha=0.2, color='red', label='Stim')
        ax_sync.legend()
    
    # Setup order parameter polar plot
    ax_order.set_xlim(-1.2, 1.2)
    ax_order.set_ylim(-1.2, 1.2)
    ax_order.set_aspect('equal')
    ax_order.set_title('Order Parameter\\n(Complex Plane)', fontweight='bold', color=text_color)
    ax_order.tick_params(colors=text_color)
    
    # Draw unit circle
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax_order.plot(np.cos(theta_circle), np.sin(theta_circle), '--', 
                 color=text_color, alpha=0.5, linewidth=1)
    ax_order.grid(True, alpha=0.3)
    
    order_vector, = ax_order.plot([], [], 'r-', linewidth=4, alpha=0.8)
    order_trail, = ax_order.plot([], [], 'r-', alpha=0.3, linewidth=1)
    order_point, = ax_order.plot([], [], 'ro', markersize=8)
    
    # Setup phase coherence
    ax_coherence.set_xlim(t[0], t[-1])
    ax_coherence.set_ylim(-np.pi, np.pi)
    ax_coherence.set_xlabel('Time (s)', color=text_color)
    ax_coherence.set_ylabel('Phase Deviation (rad)', color=text_color)
    ax_coherence.set_title('Phase Coherence (Deviation from Mean)', fontweight='bold', color=text_color)
    ax_coherence.tick_params(colors=text_color)
    ax_coherence.grid(True, alpha=0.3)
    ax_coherence.axhline(0, color=text_color, linestyle='-', alpha=0.5)
    
    # Phase deviation lines
    colors = plt.cm.tab10(np.linspace(0, 1, num_nodes))
    coherence_lines = []
    for i in range(num_nodes):
        line, = ax_coherence.plot([], [], color=colors[i], alpha=0.7, linewidth=1.5)
        coherence_lines.append(line)
    
    # Global info text
    info_text = fig.text(0.02, 0.95, '', fontsize=14, fontweight='bold', color=text_color,
                        bbox=dict(boxstyle='round,pad=0.5', facecolor=bg_color, 
                        edgecolor=text_color, alpha=0.9))
    
    # Order parameter trail storage
    order_trail_data = {'x': [], 'y': []}
    trail_length = 50
    
    def animate(frame):
        """Enhanced animation function."""
        time_idx = frame
        current_time = t[time_idx]
        current_phases = phases[time_idx, :]
        
        # Update network nodes with phase hands
        for i in range(num_nodes):
            x, y = pos[i]
            phase = current_phases[i]
            
            # Phase hand (from center of node outward)
            hand_length = 0.25
            hand_x = [x, x + hand_length * np.cos(phase)]
            hand_y = [y, y + hand_length * np.sin(phase)]
            
            # Color hand by phase
            hue = (phase + np.pi) / (2 * np.pi)
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            hand_color = rgb
            
            phase_hands[i].set_data(hand_x, hand_y)
            phase_hands[i].set_color(hand_color)
            
            # Update synchronization indicator
            sync_strength = order_param[time_idx]
            sync_indicators[i].set_linewidth(3 * sync_strength)
            sync_indicators[i].set_alpha(sync_strength * 0.7)
            
            # Pulse effect for stimulation targets
            if stimulation and i in stimulation.target_nodes and stimulation.is_active(current_time):
                # Pulsing effect during stimulation
                pulse_factor = 1 + 0.3 * np.sin(2 * np.pi * 5 * current_time)
                node_circles[i].set_radius(0.3 * pulse_factor)
                node_circles[i].set_edgecolor('orange')
                node_circles[i].set_linewidth(6)
            else:
                node_circles[i].set_radius(0.3)
                if stimulation and i in stimulation.target_nodes:
                    node_circles[i].set_edgecolor('red')
                    node_circles[i].set_linewidth(4)
                else:
                    node_circles[i].set_edgecolor('black')
                    node_circles[i].set_linewidth(2)
        
        # Update synchronization plot
        sync_line.set_data(t[:time_idx+1], order_param[:time_idx+1])
        sync_marker.set_data([current_time], [order_param[time_idx]])
        current_time_line.set_xdata([current_time, current_time])
        
        # Update order parameter in complex plane
        mean_complex = np.mean(np.exp(1j * current_phases))
        order_real = np.real(mean_complex)
        order_imag = np.imag(mean_complex)
        
        # Order parameter vector
        order_vector.set_data([0, order_real], [0, order_imag])
        order_point.set_data([order_real], [order_imag])
        
        # Order parameter trail
        order_trail_data['x'].append(order_real)
        order_trail_data['y'].append(order_imag)
        if len(order_trail_data['x']) > trail_length:
            order_trail_data['x'].pop(0)
            order_trail_data['y'].pop(0)
        
        order_trail.set_data(order_trail_data['x'], order_trail_data['y'])
        
        # Update phase coherence
        mean_phase = np.angle(mean_complex)
        for i in range(num_nodes):
            phase_dev = phases[:time_idx+1, i] - mean_phase
            # Wrap to [-π, π]
            phase_dev = np.angle(np.exp(1j * phase_dev))
            coherence_lines[i].set_data(t[:time_idx+1], phase_dev)
        
        # Update info text
        stim_status = ''
        if stimulation:
            if stimulation.is_active(current_time):
                stim_status = '⚡ STIMULATION ACTIVE'
            else:
                stim_status = '🔵 NO STIMULATION'
        
        sync_level = "HIGH" if order_param[time_idx] > 0.8 else "MEDIUM" if order_param[time_idx] > 0.5 else "LOW"
        
        info_text.set_text(
            f'Time: {current_time:.1f}s | Sync: {order_param[time_idx]:.3f} ({sync_level})\\n'
            f'{stim_status}\\n'
            f'Nodes: {num_nodes} | Coupling: {network.coupling_strength}'
        )
        
        return (node_circles + phase_hands + sync_indicators + 
               [sync_line, sync_marker, current_time_line, order_vector, 
                order_trail, order_point] + coherence_lines + [info_text])
    
    # Create animation
    print(f"  Creating animation: {len(t)} frames at {fps} FPS...")
    anim = animation.FuncAnimation(fig, animate, frames=len(t),
                                  interval=1000//fps, blit=False, repeat=True)
    
    # Save video
    print(f"  Rendering video...")
    try:
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(
                fps=fps, 
                metadata={'title': 'Kuramoto Network Dynamics', 'artist': 'NetworkDynamics'},
                bitrate=1800
            )
            anim.save(save_path, writer=writer, dpi=150)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=fps, dpi=120)
        
        print(f"✅ Created enhanced network video: {save_path}")
        
    except Exception as e:
        print(f"❌ Video creation failed: {e}")
        # Try GIF fallback
        gif_path = save_path.rsplit('.', 1)[0] + '.gif'
        anim.save(gif_path, writer='pillow', fps=max(10, fps//2))
        print(f"✅ Created GIF fallback: {gif_path}")
        save_path = gif_path
    
    plt.close(fig)
    return save_path


def create_kuramoto_topology_with_phases(network, trajectory: np.ndarray, t: np.ndarray,
                                       time_indices: List[int], stimulation=None,
                                       save_path: str = "kuramoto_topology_phases.png") -> str:
    """
    Create static plot showing network topology with phase states at multiple times.
    
    Args:
        network: Kuramoto NetworkSystem object
        trajectory: Network trajectory  
        t: Time array
        time_indices: List of time indices to show
        stimulation: Optional stimulation protocol
        save_path: Path to save figure
        
    Returns:
        Path to saved figure
    """
    num_snapshots = len(time_indices)
    cols = min(4, num_snapshots)
    rows = (num_snapshots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    if num_snapshots == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    fig.suptitle(f'🌀 {network.name}: Phase States at Different Times', 
                fontsize=16, fontweight='bold')
    
    # Prepare data
    num_nodes = network.num_nodes
    node_dim = network.node_dim
    traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
    phases = np.arctan2(traj_matrix[:, :, 1], traj_matrix[:, :, 0])
    
    # Network layout
    if network.topology.number_of_edges() == num_nodes:  # Ring
        pos = nx.circular_layout(network.topology, scale=1.5)
    else:
        pos = nx.spring_layout(network.topology, seed=42, scale=1.5)
    
    for plot_idx, time_idx in enumerate(time_indices):
        ax = axes[plot_idx]
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_aspect('equal')
        ax.axis('off')
        
        current_time = t[time_idx]
        current_phases = phases[time_idx, :]
        
        # Stimulation status
        stim_active = stimulation and stimulation.is_active(current_time)
        title_color = 'red' if stim_active else 'black'
        stim_text = ' (STIMULATION)' if stim_active else ''
        
        ax.set_title(f'Time: {current_time:.1f}s{stim_text}', 
                    fontsize=12, fontweight='bold', color=title_color)
        
        # Draw edges
        nx.draw_networkx_edges(network.topology, pos, ax=ax,
                              edge_color='gray', width=2, alpha=0.5)
        
        # Draw nodes with phase indicators
        for i in range(num_nodes):
            x, y = pos[i]
            phase = current_phases[i]
            
            # Node appearance
            if stimulation and i in stimulation.target_nodes:
                if stim_active:
                    node_color = '#FF6B6B'
                    edge_color = 'red'
                    edge_width = 4
                    node_size = 0.15
                else:
                    node_color = '#FFE5E5'
                    edge_color = 'red'
                    edge_width = 3
                    node_size = 0.12
            else:
                node_color = '#4ECDC4'
                edge_color = 'black'
                edge_width = 2
                node_size = 0.12
            
            # Draw node circle
            circle = Circle((x, y), node_size, facecolor=node_color, 
                           edgecolor=edge_color, linewidth=edge_width, alpha=0.8)
            ax.add_patch(circle)
            
            # Draw phase hand
            hand_length = node_size * 0.8
            hand_x = [x, x + hand_length * np.cos(phase)]
            hand_y = [y, y + hand_length * np.sin(phase)]
            
            # Color hand by phase
            hue = (phase + np.pi) / (2 * np.pi)
            rgb = colorsys.hsv_to_rgb(hue, 0.9, 0.7)
            
            ax.plot(hand_x, hand_y, '-', color=rgb, linewidth=3, alpha=0.9)
            ax.plot(hand_x[1], hand_y[1], 'o', color=rgb, markersize=6)
            
            # Node label
            ax.text(x, y - node_size - 0.1, str(i), ha='center', va='center',
                   fontsize=10, fontweight='bold')
        
        # Compute and show order parameter for this time
        order_complex = np.mean(np.exp(1j * current_phases))
        order_magnitude = abs(order_complex)
        
        # Add order parameter text
        ax.text(0, -1.8, f'Order: {order_magnitude:.3f}', ha='center', va='center',
               fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Hide unused subplots
    for i in range(num_snapshots, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Created topology with phases: {save_path}")
    return save_path


def create_presentation_kuramoto_video(network, trajectory: np.ndarray, t: np.ndarray,
                                     stimulation=None, title: str = None) -> str:
    """
    Create presentation-optimized Kuramoto video.
    
    Clean, bold styling perfect for conference presentations.
    """
    if title is None:
        title = f"kuramoto_presentation_{network.num_nodes}nodes.mp4"
    
    return create_kuramoto_network_video(
        network, trajectory, t, stimulation, title, fps=24, style="presentation"
    )


# Convenience function for quick Kuramoto visualization
def quick_kuramoto_network_video(network, trajectory, t, stimulation=None):
    """
    Quick function to create Kuramoto network video with sensible defaults.
    
    Args:
        network: Kuramoto NetworkSystem
        trajectory: Simulation trajectory
        t: Time array
        stimulation: Optional stimulation protocol
        
    Returns:
        Path to created video
    """
    return create_kuramoto_network_video(
        network, trajectory, t, stimulation, 
        "kuramoto_network_dynamics.mp4", fps=20, style="scientific"
    )