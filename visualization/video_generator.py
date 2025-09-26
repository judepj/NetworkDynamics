"""
Advanced Animation and Video Generation for Network Dynamics

This module creates stunning videos and animations perfect for presentations,
papers, and dynamic exploration of seizure network dynamics.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyBboxPatch
import networkx as nx
import imageio
from typing import Dict, List, Tuple, Optional, Any, Union
import os
from pathlib import Path
import subprocess


class NetworkVideoGenerator:
    """
    Create professional-quality videos and animations of network dynamics.
    
    Perfect for presentations, papers, and sharing seizure research findings.
    """
    
    def __init__(self, style: str = "scientific", dpi: int = 150, fps: int = 30):
        """
        Initialize video generator.
        
        Args:
            style: Visual style ('scientific', 'presentation', 'dark', 'colorful')
            dpi: Resolution for video frames
            fps: Frames per second for video output
        """
        self.style = style
        self.dpi = dpi
        self.fps = fps
        self._setup_style()
    
    def _setup_style(self):
        """Configure matplotlib style based on chosen theme."""
        if self.style == "scientific":
            plt.style.use('default')
            self.bg_color = 'white'
            self.text_color = 'black'
            self.grid_color = 'lightgray'
            self.cmap = 'viridis'
        
        elif self.style == "presentation":
            plt.style.use('seaborn-v0_8-talk')
            self.bg_color = '#f8f9fa'
            self.text_color = '#2E86AB'
            self.grid_color = '#dee2e6'
            self.cmap = 'plasma'
        
        elif self.style == "dark":
            plt.style.use('dark_background')
            self.bg_color = '#0d1117'
            self.text_color = 'white'
            self.grid_color = '#30363d'
            self.cmap = 'hot'
        
        elif self.style == "colorful":
            plt.style.use('seaborn-v0_8-colorblind')
            self.bg_color = 'white'
            self.text_color = '#2E86AB'
            self.grid_color = 'lightgray'
            self.cmap = 'Set3'
    
    def create_network_evolution_video(self, network_system, trajectory: np.ndarray,
                                     t: np.ndarray, save_path: str = "network_evolution.mp4",
                                     frame_skip: int = 2, show_trails: bool = True,
                                     stimulation_protocol = None) -> str:
        """
        Create stunning video of network evolution over time.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            save_path: Path to save video file
            frame_skip: Skip frames for smoother video
            show_trails: Show trails of node movement
            stimulation_protocol: Optional stimulation protocol to highlight
            
        Returns:
            Path to saved video file
        """
        print(f"🎬 Creating network evolution video...")
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        # Set up the figure with professional styling
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), facecolor=self.bg_color)
        
        # Network layout
        pos = nx.spring_layout(network_system.topology, seed=42)
        
        # Color map for nodes
        colors = plt.cm.get_cmap(self.cmap)(np.linspace(0, 1, num_nodes))
        
        # Initialize plot elements
        node_artists = []
        trail_artists = []
        
        # Setup network plot (left panel)
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_ylim(-1.5, 1.5)
        ax1.set_aspect('equal')
        ax1.set_facecolor(self.bg_color)
        ax1.tick_params(colors=self.text_color)
        
        # Draw edges (static)
        nx.draw_networkx_edges(network_system.topology, pos, ax=ax1,
                              edge_color=self.grid_color, width=2, alpha=0.6)
        
        # Initialize node circles
        for i in range(num_nodes):
            x, y = pos[i]
            circle = Circle((x, y), 0.08, facecolor=colors[i], 
                           edgecolor='black', linewidth=2, alpha=0.8)
            node_artists.append(circle)
            ax1.add_patch(circle)
            
            # Add node labels
            ax1.text(x, y, str(i), ha='center', va='center', 
                    fontsize=10, fontweight='bold', color='white')
            
            # Initialize trails if requested
            if show_trails:
                trail, = ax1.plot([], [], alpha=0.4, linewidth=2, color=colors[i])
                trail_artists.append(trail)
        
        # Setup synchronization plot (right panel)
        ax2.set_xlim(t[0], t[-1])
        ax2.set_ylim(0, 1)
        ax2.set_xlabel('Time (s)', color=self.text_color, fontsize=12)
        ax2.set_ylabel('Order Parameter', color=self.text_color, fontsize=12)
        ax2.set_facecolor(self.bg_color)
        ax2.tick_params(colors=self.text_color)
        ax2.grid(True, alpha=0.3, color=self.grid_color)
        
        # Compute full order parameter
        order_param = network_system.compute_order_parameter(trajectory)
        sync_line, = ax2.plot([], [], linewidth=3, color='#FF6B6B', label='Synchronization')
        current_time_line = ax2.axvline(t[0], color='orange', linestyle='--', linewidth=2, alpha=0.8)
        
        # Add stimulation markers if provided
        if stimulation_protocol:
            ax2.axvspan(stimulation_protocol.start_time, stimulation_protocol.end_time,
                       alpha=0.2, color='red', label='Stimulation Period')
        
        ax2.legend(loc='upper right')
        
        # Title and info
        title = fig.suptitle(f'{network_system.name} - Evolution Over Time', 
                           fontsize=16, fontweight='bold', color=self.text_color)
        
        # Time and info text
        time_text = fig.text(0.02, 0.95, '', fontsize=12, color=self.text_color,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor=self.bg_color, alpha=0.8))
        
        # Trail storage for smooth movement
        trail_data = {i: {'x': [], 'y': []} for i in range(num_nodes)}
        max_trail_length = 50
        
        def animate(frame):
            """Animation function for each frame."""
            time_idx = frame * frame_skip
            if time_idx >= len(t):
                time_idx = len(t) - 1
            
            current_time = t[time_idx]
            current_state = traj_matrix[time_idx, :, :]
            
            # Update node positions and colors based on activity
            for i in range(num_nodes):
                circle = node_artists[i]
                x_pos, y_pos = pos[i]
                
                # Compute activity-based properties
                if node_dim >= 2:
                    # Phase-based coloring
                    phase = np.arctan2(current_state[i, 1], current_state[i, 0])
                    magnitude = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
                    
                    # Dynamic size based on magnitude
                    base_size = 0.06
                    dynamic_size = base_size + 0.04 * (magnitude / np.max([
                        np.sqrt(s[0]**2 + s[1]**2) for s in current_state
                    ]))
                    circle.set_radius(dynamic_size)
                    
                    # Color based on phase
                    hue = (phase + np.pi) / (2 * np.pi)
                    color = plt.cm.hsv(hue)
                    circle.set_facecolor(color)
                    
                    # Add slight position jitter for dynamic effect
                    jitter_x = 0.02 * np.sin(phase)
                    jitter_y = 0.02 * np.cos(phase)
                    circle.set_center((x_pos + jitter_x, y_pos + jitter_y))
                    
                    # Update trails
                    if show_trails:
                        trail_data[i]['x'].append(x_pos + jitter_x)
                        trail_data[i]['y'].append(y_pos + jitter_y)
                        
                        # Limit trail length
                        if len(trail_data[i]['x']) > max_trail_length:
                            trail_data[i]['x'].pop(0)
                            trail_data[i]['y'].pop(0)
                        
                        trail_artists[i].set_data(trail_data[i]['x'], trail_data[i]['y'])
                else:
                    # Activity-based coloring for 1D systems
                    activity = current_state[i, 0]
                    normalized_activity = (activity - np.min(current_state)) / (
                        np.max(current_state) - np.min(current_state) + 1e-10
                    )
                    
                    color = plt.cm.viridis(normalized_activity)
                    circle.set_facecolor(color)
                    
                    # Dynamic size
                    size = 0.06 + 0.04 * abs(activity) / (np.max(np.abs(current_state)) + 1e-10)
                    circle.set_radius(size)
            
            # Update synchronization plot
            current_sync = order_param[:time_idx + 1]
            current_t = t[:time_idx + 1]
            sync_line.set_data(current_t, current_sync)
            current_time_line.set_xdata([current_time, current_time])
            
            # Update time display
            sync_value = order_param[time_idx] if time_idx < len(order_param) else 0
            time_text.set_text(f'Time: {current_time:.2f}s\\nSync: {sync_value:.3f}\\nNodes: {num_nodes}')
            
            return node_artists + trail_artists + [sync_line, current_time_line, time_text]
        
        # Create animation
        total_frames = len(t) // frame_skip
        anim = animation.FuncAnimation(
            fig, animate, frames=total_frames,
            interval=1000//self.fps, blit=False, repeat=True
        )
        
        # Save video
        print(f"  Rendering {total_frames} frames at {self.fps} FPS...")
        
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(fps=self.fps, metadata={'artist': 'NetworkDynamics'})
            anim.save(save_path, writer=writer, dpi=self.dpi)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=self.fps, dpi=self.dpi)
        else:
            print(f"Warning: Unknown format for {save_path}, saving as MP4")
            save_path = save_path.rsplit('.', 1)[0] + '.mp4'
            writer = animation.FFMpegWriter(fps=self.fps, metadata={'artist': 'NetworkDynamics'})
            anim.save(save_path, writer=writer, dpi=self.dpi)
        
        plt.close(fig)
        print(f"✅ Created network evolution video: {save_path}")
        return save_path
    
    def create_seizure_propagation_video(self, network_system, trajectory: np.ndarray,
                                       t: np.ndarray, seizure_onset_time: float,
                                       save_path: str = "seizure_propagation.mp4") -> str:
        """
        Create specialized video showing seizure propagation through network.
        
        Args:
            network_system: NetworkSystem object  
            trajectory: Network trajectory
            t: Time array
            seizure_onset_time: When seizure begins
            save_path: Path to save video
            
        Returns:
            Path to saved video file
        """
        print(f"🧠 Creating seizure propagation video...")
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        # Find seizure onset index
        onset_idx = np.argmin(np.abs(t - seizure_onset_time))
        
        # Set up figure for seizure-specific visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), facecolor=self.bg_color)
        
        # Network layout
        pos = nx.spring_layout(network_system.topology, seed=42)
        
        # Panel 1: Network topology with seizure spread
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_ylim(-1.5, 1.5)
        ax1.set_aspect('equal')
        ax1.set_title('🧠 Seizure Propagation', fontsize=14, fontweight='bold', color=self.text_color)
        ax1.set_facecolor(self.bg_color)
        
        # Draw structural connections
        nx.draw_networkx_edges(network_system.topology, pos, ax=ax1,
                              edge_color=self.grid_color, width=1, alpha=0.4)
        
        # Initialize seizure nodes
        seizure_artists = []
        node_labels = []
        
        for i in range(num_nodes):
            x, y = pos[i]
            
            # Base node (healthy state)
            base_circle = Circle((x, y), 0.06, facecolor='lightblue', 
                               edgecolor='black', linewidth=1, alpha=0.6)
            ax1.add_patch(base_circle)
            
            # Seizure activity circle (will grow during seizure)
            seizure_circle = Circle((x, y), 0.02, facecolor='red', alpha=0)
            seizure_artists.append(seizure_circle)
            ax1.add_patch(seizure_circle)
            
            # Node label
            label = ax1.text(x, y, str(i), ha='center', va='center', 
                           fontsize=8, fontweight='bold', color='white')
            node_labels.append(label)
        
        # Panel 2: Order parameter evolution
        ax2.set_xlim(t[0], t[-1])
        ax2.set_ylim(0, 1)
        ax2.set_xlabel('Time (s)', color=self.text_color)
        ax2.set_ylabel('Order Parameter', color=self.text_color)
        ax2.set_title('🎯 Synchronization Level', fontsize=14, fontweight='bold', color=self.text_color)
        ax2.set_facecolor(self.bg_color)
        ax2.tick_params(colors=self.text_color)
        ax2.grid(True, alpha=0.3, color=self.grid_color)
        
        # Mark seizure onset
        ax2.axvline(seizure_onset_time, color='red', linestyle='--', 
                   linewidth=2, alpha=0.8, label='Seizure Onset')
        
        order_param = network_system.compute_order_parameter(trajectory)
        sync_line, = ax2.plot([], [], linewidth=3, color='#FF6B6B')
        current_time_marker = ax2.axvline(t[0], color='orange', linewidth=2)
        
        # Panel 3: Activity heatmap
        ax3.set_title('🔥 Node Activity Heatmap', fontsize=14, fontweight='bold', color=self.text_color)
        ax3.set_xlabel('Time (s)', color=self.text_color)
        ax3.set_ylabel('Node Index', color=self.text_color)
        ax3.set_facecolor(self.bg_color)
        ax3.tick_params(colors=self.text_color)
        
        # Full heatmap (static background)
        activity_data = traj_matrix[:, :, 0].T
        im = ax3.imshow(activity_data, aspect='auto', cmap=self.cmap,
                       extent=[t[0], t[-1], 0, num_nodes-1], alpha=0.7)
        
        # Current time indicator
        time_indicator = ax3.axvline(t[0], color='white', linewidth=3)
        
        # Panel 4: Phase space (for 2D+ systems)
        ax4.set_title('🌀 Phase Space Dynamics', fontsize=14, fontweight='bold', color=self.text_color)
        ax4.set_facecolor(self.bg_color)
        ax4.tick_params(colors=self.text_color)
        ax4.grid(True, alpha=0.3, color=self.grid_color)
        
        phase_traces = []
        if node_dim >= 2:
            ax4.set_xlabel('Variable 1', color=self.text_color)
            ax4.set_ylabel('Variable 2', color=self.text_color)
            
            # Set limits based on data range
            x_range = [np.min(traj_matrix[:, :, 0]), np.max(traj_matrix[:, :, 0])]
            y_range = [np.min(traj_matrix[:, :, 1]), np.max(traj_matrix[:, :, 1])]
            ax4.set_xlim(x_range[0] * 1.1, x_range[1] * 1.1)
            ax4.set_ylim(y_range[0] * 1.1, y_range[1] * 1.1)
            
            for i in range(num_nodes):
                trace, = ax4.plot([], [], alpha=0.7, linewidth=2, color=colors[i])
                phase_traces.append(trace)
        
        # Global info text
        info_text = fig.text(0.02, 0.02, '', fontsize=10, color=self.text_color,
                           bbox=dict(boxstyle="round,pad=0.5", facecolor=self.bg_color, alpha=0.8))
        
        def animate_seizure(frame):
            """Animate seizure propagation."""
            time_idx = frame * frame_skip
            if time_idx >= len(t):
                time_idx = len(t) - 1
            
            current_time = t[time_idx]
            current_state = traj_matrix[time_idx, :, :]
            
            # Update seizure visualization
            for i in range(num_nodes):
                seizure_circle = seizure_artists[i]
                
                # Compute seizure intensity (example: based on activity level)
                if node_dim >= 2:
                    intensity = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
                    max_intensity = np.max([np.sqrt(s[0]**2 + s[1]**2) for s in current_state])
                else:
                    intensity = abs(current_state[i, 0])
                    max_intensity = np.max(np.abs(current_state[:, 0]))
                
                normalized_intensity = intensity / (max_intensity + 1e-10)
                
                # Seizure visualization
                if current_time >= seizure_onset_time:
                    # Post-onset: show seizure activity
                    seizure_alpha = min(0.8, normalized_intensity)
                    seizure_radius = 0.03 + 0.08 * normalized_intensity
                    seizure_circle.set_alpha(seizure_alpha)
                    seizure_circle.set_radius(seizure_radius)
                    
                    # Pulsing effect
                    pulse_factor = 1 + 0.3 * np.sin(2 * np.pi * 5 * (current_time - seizure_onset_time))
                    seizure_circle.set_radius(seizure_radius * pulse_factor)
                else:
                    # Pre-onset: minimal activity
                    seizure_circle.set_alpha(0.1 * normalized_intensity)
                    seizure_circle.set_radius(0.02)
            
            # Update synchronization plot
            sync_line.set_data(t[:time_idx + 1], order_param[:time_idx + 1])
            current_time_marker.set_xdata([current_time, current_time])
            
            # Update heatmap time indicator
            time_indicator.set_xdata([current_time, current_time])
            
            # Update phase space
            if node_dim >= 2:
                for i in range(num_nodes):
                    phase_traces[i].set_data(
                        traj_matrix[:time_idx + 1, i, 0],
                        traj_matrix[:time_idx + 1, i, 1]
                    )
            
            # Update info text
            seizure_status = "ICTAL" if current_time >= seizure_onset_time else "PRE-ICTAL"
            info_text.set_text(
                f'Time: {current_time:.2f}s | Status: {seizure_status}\\n' +
                f'Synchronization: {order_param[time_idx]:.3f}\\n' +
                f'Network: {num_nodes} nodes, {network_system.topology.number_of_edges()} edges'
            )
            
            return seizure_artists + [sync_line, current_time_marker, time_indicator, info_text] + phase_traces
        
        # Create animation
        total_frames = len(t) // frame_skip
        anim = animation.FuncAnimation(
            fig, animate_seizure, frames=total_frames,
            interval=1000//self.fps, blit=False, repeat=True
        )
        
        # Save video
        print(f"  Rendering seizure propagation: {total_frames} frames...")
        
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(
                fps=self.fps, 
                metadata={'title': 'Seizure Propagation', 'artist': 'NetworkDynamics'},
                bitrate=1800
            )
            anim.save(save_path, writer=writer, dpi=self.dpi)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=self.fps, dpi=self.dpi)
        
        plt.close(fig)
        print(f"✅ Created seizure propagation video: {save_path}")
        return save_path
    
    def create_stimulation_comparison_video(self, network_system,
                                          trajectory_control: np.ndarray,
                                          trajectory_stimulated: np.ndarray,
                                          t: np.ndarray, stimulation_protocol,
                                          save_path: str = "stimulation_comparison.mp4") -> str:
        """
        Create side-by-side video comparing control vs stimulated networks.
        
        Args:
            network_system: NetworkSystem object
            trajectory_control: Control trajectory
            trajectory_stimulated: Stimulated trajectory
            t: Time array
            stimulation_protocol: Stimulation protocol used
            save_path: Path to save video
            
        Returns:
            Path to saved video file
        """
        print(f"⚡ Creating stimulation comparison video...")
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        
        traj_ctrl = trajectory_control.reshape(len(t), num_nodes, node_dim)
        traj_stim = trajectory_stimulated.reshape(len(t), num_nodes, node_dim)
        
        # Set up side-by-side comparison
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), facecolor=self.bg_color)
        
        # Network layout
        pos = nx.spring_layout(network_system.topology, seed=42)
        
        # Setup both network plots
        for ax, title, color_scheme in [(ax1, '🔵 Control Network', 'blues'), 
                                       (ax2, '🔴 Stimulated Network', 'reds')]:
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            ax.set_aspect('equal')
            ax.set_title(title, fontsize=14, fontweight='bold', color=self.text_color)
            ax.set_facecolor(self.bg_color)
            
            # Draw edges
            nx.draw_networkx_edges(network_system.topology, pos, ax=ax,
                                  edge_color=self.grid_color, width=1, alpha=0.5)
        
        # Initialize node artists for both networks
        ctrl_artists = []
        stim_artists = []
        
        for i in range(num_nodes):
            x, y = pos[i]
            
            # Control network nodes
            ctrl_circle = Circle((x, y), 0.08, facecolor='lightblue', 
                               edgecolor='black', linewidth=2)
            ctrl_artists.append(ctrl_circle)
            ax1.add_patch(ctrl_circle)
            ax1.text(x, y, str(i), ha='center', va='center', fontsize=8, fontweight='bold')
            
            # Stimulated network nodes
            stim_circle = Circle((x, y), 0.08, facecolor='lightcoral',
                               edgecolor='black', linewidth=2)
            stim_artists.append(stim_circle)
            ax2.add_patch(stim_circle)
            ax2.text(x, y, str(i), ha='center', va='center', fontsize=8, fontweight='bold')
            
            # Highlight stimulation targets
            if i in stimulation_protocol.target_nodes:
                highlight = Circle((x, y), 0.12, fill=False, edgecolor='orange', linewidth=4)
                ax2.add_patch(highlight)
        
        # Setup synchronization comparison (bottom left)
        ax3.set_xlim(t[0], t[-1])
        ax3.set_ylim(0, 1)
        ax3.set_xlabel('Time (s)', color=self.text_color)
        ax3.set_ylabel('Order Parameter', color=self.text_color)
        ax3.set_title('📊 Synchronization Comparison', fontsize=14, fontweight='bold', color=self.text_color)
        ax3.set_facecolor(self.bg_color)
        ax3.tick_params(colors=self.text_color)
        ax3.grid(True, alpha=0.3, color=self.grid_color)
        
        # Mark stimulation period
        ax3.axvspan(stimulation_protocol.start_time, stimulation_protocol.end_time,
                   alpha=0.2, color='orange', label='Stimulation')
        
        order_ctrl = network_system.compute_order_parameter(trajectory_control)
        order_stim = network_system.compute_order_parameter(trajectory_stimulated)
        
        ctrl_sync_line, = ax3.plot([], [], linewidth=3, color='blue', label='Control', alpha=0.8)
        stim_sync_line, = ax3.plot([], [], linewidth=3, color='red', label='Stimulated', alpha=0.8)
        current_time_line = ax3.axvline(t[0], color='orange', linestyle='--', linewidth=2)
        
        ax3.legend()
        
        # Setup difference plot (bottom right)
        ax4.set_xlim(t[0], t[-1])
        ax4.set_xlabel('Time (s)', color=self.text_color)
        ax4.set_ylabel('Difference (Stim - Control)', color=self.text_color)
        ax4.set_title('📈 Stimulation Effect', fontsize=14, fontweight='bold', color=self.text_color)
        ax4.set_facecolor(self.bg_color)
        ax4.tick_params(colors=self.text_color)
        ax4.grid(True, alpha=0.3, color=self.grid_color)
        ax4.axhline(0, color=self.text_color, linestyle='-', alpha=0.5)
        
        difference = order_stim - order_ctrl
        diff_line, = ax4.plot([], [], linewidth=3, color='purple', alpha=0.8)
        diff_time_line = ax4.axvline(t[0], color='orange', linestyle='--', linewidth=2)
        
        # Global title and info
        fig.suptitle(f'⚡ Stimulation Response Analysis: {network_system.name}', 
                    fontsize=16, fontweight='bold', color=self.text_color)
        
        # Global info text
        info_text = fig.text(0.02, 0.95, '', fontsize=10, color=self.text_color,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor=self.bg_color, alpha=0.8))
        
        def animate_comparison(frame):
            """Animate stimulation comparison."""
            time_idx = min(frame * 2, len(t) - 1)  # Slower progression
            current_time = t[time_idx]
            
            # Get current states
            ctrl_state = traj_ctrl[time_idx, :, :]
            stim_state = traj_stim[time_idx, :, :]
            
            # Update node visualizations
            for i in range(num_nodes):
                # Control network
                if node_dim >= 2:
                    ctrl_magnitude = np.sqrt(ctrl_state[i, 0]**2 + ctrl_state[i, 1]**2)
                    ctrl_phase = np.arctan2(ctrl_state[i, 1], ctrl_state[i, 0])
                    ctrl_color = plt.cm.hsv((ctrl_phase + np.pi) / (2 * np.pi))
                else:
                    ctrl_magnitude = abs(ctrl_state[i, 0])
                    ctrl_color = plt.cm.viridis(ctrl_magnitude / (np.max(np.abs(ctrl_state)) + 1e-10))
                
                ctrl_artists[i].set_facecolor(ctrl_color)
                ctrl_artists[i].set_radius(0.05 + 0.05 * ctrl_magnitude / (np.max([
                    np.sqrt(s[0]**2 + s[1]**2) if node_dim >= 2 else abs(s[0]) for s in ctrl_state
                ]) + 1e-10))
                
                # Stimulated network  
                if node_dim >= 2:
                    stim_magnitude = np.sqrt(stim_state[i, 0]**2 + stim_state[i, 1]**2)
                    stim_phase = np.arctan2(stim_state[i, 1], stim_state[i, 0])
                    stim_color = plt.cm.hsv((stim_phase + np.pi) / (2 * np.pi))
                else:
                    stim_magnitude = abs(stim_state[i, 0])
                    stim_color = plt.cm.viridis(stim_magnitude / (np.max(np.abs(stim_state)) + 1e-10))
                
                stim_artists[i].set_facecolor(stim_color)
                stim_artists[i].set_radius(0.05 + 0.05 * stim_magnitude / (np.max([
                    np.sqrt(s[0]**2 + s[1]**2) if node_dim >= 2 else abs(s[0]) for s in stim_state
                ]) + 1e-10))
                
                # Stimulation effect highlighting
                if (i in stimulation_protocol.target_nodes and 
                    stimulation_protocol.is_active(current_time)):
                    # Add pulsing effect during stimulation
                    pulse_factor = 1 + 0.5 * np.sin(2 * np.pi * 10 * current_time)
                    current_radius = stim_artists[i].get_radius()
                    stim_artists[i].set_radius(current_radius * pulse_factor)
                    stim_artists[i].set_edgecolor('orange')
                    stim_artists[i].set_linewidth(4)
                else:
                    stim_artists[i].set_edgecolor('black')
                    stim_artists[i].set_linewidth(2)
            
            # Update synchronization plots
            ctrl_sync_line.set_data(t[:time_idx + 1], order_ctrl[:time_idx + 1])
            stim_sync_line.set_data(t[:time_idx + 1], order_stim[:time_idx + 1])
            current_time_line.set_xdata([current_time, current_time])
            
            # Update difference plot
            diff_line.set_data(t[:time_idx + 1], difference[:time_idx + 1])
            diff_time_line.set_xdata([current_time, current_time])
            
            # Update time indicators
            time_indicator.set_xdata([current_time, current_time])
            
            # Update info text
            stim_status = "ACTIVE" if stimulation_protocol.is_active(current_time) else "INACTIVE"
            effect_magnitude = difference[time_idx] if time_idx < len(difference) else 0
            
            info_text.set_text(
                f'Time: {current_time:.2f}s | Stimulation: {stim_status}\\n' +
                f'Control Sync: {order_ctrl[time_idx]:.3f} | Stimulated Sync: {order_stim[time_idx]:.3f}\\n' +
                f'Effect Size: {effect_magnitude:.3f}'
            )
            
            return (ctrl_artists + stim_artists + [ctrl_sync_line, stim_sync_line, 
                   current_time_line, diff_line, diff_time_line, time_indicator, info_text])
        
        # Create animation
        total_frames = len(t) // 2  # Slower for detailed comparison
        anim = animation.FuncAnimation(
            fig, animate_comparison, frames=total_frames,
            interval=1000//self.fps, blit=False, repeat=True
        )
        
        # Save video
        print(f"  Rendering comparison: {total_frames} frames...")
        
        if save_path.endswith('.mp4'):
            writer = animation.FFMpegWriter(
                fps=self.fps,
                metadata={'title': 'Stimulation Comparison', 'artist': 'NetworkDynamics'},
                bitrate=2000
            )
            anim.save(save_path, writer=writer, dpi=self.dpi)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=self.fps, dpi=self.dpi)
        
        plt.close(fig)
        print(f"✅ Created stimulation comparison video: {save_path}")
        return save_path
    
    def create_presentation_video(self, network_system, trajectory: np.ndarray,
                                t: np.ndarray, save_path: str = "presentation.mp4",
                                title: str = None, subtitle: str = None) -> str:
        """
        Create clean, presentation-ready video perfect for talks and demos.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            save_path: Path to save video
            title: Custom title
            subtitle: Custom subtitle
            
        Returns:
            Path to saved video file
        """
        print(f"🎭 Creating presentation video...")
        
        # Use presentation style
        self.style = "presentation"
        self._setup_style()
        
        # Create clean, focused visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), 
                                      facecolor='white', edgecolor='none')
        
        # Custom title
        if title is None:
            title = f"Network Dynamics: {network_system.name}"
        if subtitle is None:
            subtitle = f"{num_nodes} nodes | Coupling: {network_system.coupling_strength}"
        
        fig.suptitle(title, fontsize=20, fontweight='bold', color='#2E86AB', y=0.95)
        fig.text(0.5, 0.90, subtitle, ha='center', fontsize=14, color='#666666')
        
        # Rest of implementation follows similar pattern to previous methods
        # but with presentation-optimized styling...
        
        return self.create_network_evolution_video(
            network_system, trajectory, t, save_path, frame_skip=3, show_trails=False
        )


# Convenience functions
def quick_network_video(network_system, trajectory: np.ndarray, t: np.ndarray,
                       save_path: str = "network_video.mp4", style: str = "scientific") -> str:
    """
    Quickly create a network dynamics video.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        save_path: Where to save video
        style: Visual style
        
    Returns:
        Path to saved video
    """
    generator = NetworkVideoGenerator(style=style)
    return generator.create_network_evolution_video(network_system, trajectory, t, save_path)


def create_seizure_research_video(network_system, trajectory: np.ndarray, t: np.ndarray,
                                seizure_onset_time: float, save_path: str = "seizure_research.mp4") -> str:
    """
    Create research-quality seizure propagation video.
    
    Perfect for research presentations and papers.
    """
    generator = NetworkVideoGenerator(style="scientific", dpi=200, fps=24)
    return generator.create_seizure_propagation_video(
        network_system, trajectory, t, seizure_onset_time, save_path
    )