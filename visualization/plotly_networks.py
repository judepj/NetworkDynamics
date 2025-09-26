"""
3D Interactive Network Visualization with Plotly

This module creates stunning 3D interactive visualizations perfect for 
presentations, papers, and dynamic exploration of seizure network dynamics.
"""

import numpy as np
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from typing import Dict, List, Tuple, Optional, Any, Union
import pandas as pd


class Plotly3DNetworkVisualizer:
    """
    Create stunning 3D interactive network visualizations with Plotly.
    
    Perfect for seizure research presentations and exploring complex
    network dynamics in three-dimensional space.
    """
    
    def __init__(self, theme: str = "white"):
        """
        Initialize 3D network visualizer.
        
        Args:
            theme: Plotly theme ('white', 'plotly_dark', 'presentation')
        """
        self.theme = theme
        self.colors = px.colors.qualitative.Set3
    
    def create_3d_network_plot(self, network_system, trajectory: np.ndarray = None,
                             t: np.ndarray = None, time_idx: int = -1,
                             layout_method: str = "spring_3d",
                             save_path: str = "network_3d.html") -> str:
        """
        Create stunning 3D interactive network visualization.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Optional trajectory data for dynamic coloring
            t: Time array
            time_idx: Time index to visualize
            layout_method: 3D layout method
            save_path: Path to save HTML file
            
        Returns:
            Path to saved HTML file
        """
        # Generate 3D layout
        pos_3d = self._generate_3d_layout(network_system.topology, layout_method)
        
        # Prepare node data
        node_data = self._prepare_node_data(network_system, trajectory, t, time_idx, pos_3d)
        edge_data = self._prepare_edge_data(network_system, pos_3d, trajectory, t, time_idx)
        
        # Create 3D scatter plot for nodes
        node_trace = go.Scatter3d(
            x=node_data['x'],
            y=node_data['y'], 
            z=node_data['z'],
            mode='markers+text',
            marker=dict(
                size=node_data['size'],
                color=node_data['color'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(
                    title="Node Activity",
                    thickness=20,
                    x=1.02
                ),
                opacity=0.8,
                line=dict(width=2, color='black')
            ),
            text=node_data['labels'],
            textposition="middle center",
            textfont=dict(size=12, color='white'),
            hovertext=node_data['hover_info'],
            hoverinfo='text',
            name='Nodes'
        )
        
        # Create edge traces
        edge_traces = []
        for i, edge_coords in enumerate(edge_data['coordinates']):
            edge_trace = go.Scatter3d(
                x=edge_coords['x'],
                y=edge_coords['y'],
                z=edge_coords['z'],
                mode='lines',
                line=dict(
                    color=edge_data['colors'][i],
                    width=edge_data['widths'][i]
                ),
                hoverinfo='none',
                showlegend=False
            )
            edge_traces.append(edge_trace)
        
        # Create figure
        fig = go.Figure(data=[node_trace] + edge_traces)
        
        # Update layout for stunning appearance
        fig.update_layout(
            title=dict(
                text=f"🧠 {network_system.name} - 3D Network Dynamics",
                x=0.5,
                font=dict(size=20, color='#2E86AB')
            ),
            scene=dict(
                xaxis=dict(
                    title="X Position",
                    showgrid=True,
                    gridcolor='rgba(200,200,200,0.3)',
                    showbackground=True,
                    backgroundcolor='rgba(240,240,240,0.1)'
                ),
                yaxis=dict(
                    title="Y Position", 
                    showgrid=True,
                    gridcolor='rgba(200,200,200,0.3)',
                    showbackground=True,
                    backgroundcolor='rgba(240,240,240,0.1)'
                ),
                zaxis=dict(
                    title="Z Position",
                    showgrid=True,
                    gridcolor='rgba(200,200,200,0.3)', 
                    showbackground=True,
                    backgroundcolor='rgba(240,240,240,0.1)'
                ),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5),
                    center=dict(x=0, y=0, z=0)
                ),
                bgcolor='rgba(255,255,255,0.9)'
            ),
            width=1200,
            height=800,
            template=self.theme,
            showlegend=False
        )
        
        # Add annotations with network info
        if trajectory is not None and t is not None:
            time_info = f"Time: {t[time_idx]:.2f}s"
        else:
            time_info = "Static Network"
        
        fig.add_annotation(
            text=f"<b>Nodes:</b> {network_system.num_nodes} | <b>Edges:</b> {network_system.topology.number_of_edges()}<br>" +
                 f"<b>Coupling:</b> {network_system.coupling_strength} | <b>{time_info}</b>",
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            xanchor="left", yanchor="top",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.3)",
            borderwidth=1,
            font=dict(size=12)
        )
        
        # Save interactive plot
        pyo.plot(fig, filename=save_path, auto_open=False)
        
        print(f"✅ Created 3D interactive network: {save_path}")
        return save_path
    
    def create_temporal_network_dashboard(self, network_system, trajectory: np.ndarray,
                                        t: np.ndarray, save_path: str = "network_dashboard.html") -> str:
        """
        Create comprehensive temporal network analysis dashboard.
        
        This creates a multi-panel interactive dashboard showing:
        - 3D network evolution over time
        - Synchronization metrics
        - Node activity heatmaps
        - Interactive time controls
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            save_path: Path to save dashboard
            
        Returns:
            Path to saved HTML file
        """
        # Prepare data for dashboard
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        # Create subplot dashboard
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('3D Network Evolution', 'Synchronization Over Time', 
                          'Node Activity Heatmap', 'Phase Space Analysis'),
            specs=[[{"type": "scatter3d"}, {"type": "scatter"}],
                   [{"type": "heatmap"}, {"type": "scatter"}]],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Generate 3D layout
        pos_3d = self._generate_3d_layout(network_system.topology, "spring_3d")
        
        # Time slider for interactive exploration
        time_steps = len(t)
        frames = []
        
        for time_idx in range(0, time_steps, max(1, time_steps // 50)):  # 50 frames max
            frame_data = []
            
            # 3D Network at this time
            node_data = self._prepare_node_data(network_system, trajectory, t, time_idx, pos_3d)
            
            # Node trace for this frame
            node_trace = go.Scatter3d(
                x=node_data['x'],
                y=node_data['y'],
                z=node_data['z'],
                mode='markers+text',
                marker=dict(
                    size=node_data['size'],
                    color=node_data['color'],
                    colorscale='Viridis',
                    opacity=0.8,
                    line=dict(width=2, color='black')
                ),
                text=node_data['labels'],
                name=f'Nodes t={t[time_idx]:.2f}'
            )
            
            frame_data.append(node_trace)
            frames.append(go.Frame(data=frame_data, name=str(time_idx)))
        
        # Add initial traces
        initial_node_data = self._prepare_node_data(network_system, trajectory, t, 0, pos_3d)
        
        # 3D Network
        fig.add_trace(
            go.Scatter3d(
                x=initial_node_data['x'],
                y=initial_node_data['y'],
                z=initial_node_data['z'],
                mode='markers+text',
                marker=dict(
                    size=initial_node_data['size'],
                    color=initial_node_data['color'],
                    colorscale='Viridis',
                    opacity=0.8
                ),
                text=initial_node_data['labels'],
                name='Network Nodes'
            ),
            row=1, col=1
        )
        
        # Synchronization over time
        if hasattr(network_system, 'compute_order_parameter'):
            order_param = network_system.compute_order_parameter(trajectory)
            fig.add_trace(
                go.Scatter(
                    x=t,
                    y=order_param,
                    mode='lines',
                    line=dict(color='#FF6B6B', width=3),
                    name='Order Parameter'
                ),
                row=1, col=2
            )
        
        # Node activity heatmap
        activity_data = traj_matrix[:, :, 0].T
        fig.add_trace(
            go.Heatmap(
                z=activity_data,
                x=t,
                y=list(range(num_nodes)),
                colorscale='Viridis',
                name='Activity'
            ),
            row=2, col=1
        )
        
        # Phase space (if 2D+ nodes)
        if node_dim >= 2:
            for i in range(min(num_nodes, 5)):  # Show first 5 nodes
                fig.add_trace(
                    go.Scatter(
                        x=traj_matrix[:, i, 0],
                        y=traj_matrix[:, i, 1],
                        mode='lines',
                        name=f'Node {i} Phase',
                        opacity=0.7
                    ),
                    row=2, col=2
                )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"🧠 {network_system.name} - Comprehensive Analysis Dashboard",
            title_x=0.5,
            title_font=dict(size=20),
            template=self.theme,
            showlegend=True
        )
        
        # Add time slider
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    buttons=list([
                        dict(
                            args=[{"visible": [True, True, True, True]}],
                            label="Play",
                            method="restyle"
                        ),
                        dict(
                            args=[{"visible": [True, False, False, False]}],
                            label="Network Only",
                            method="restyle"
                        )
                    ]),
                    pad={"r": 10, "t": 10},
                    showactive=True,
                    x=0.01,
                    xanchor="left",
                    y=1.02,
                    yanchor="top"
                ),
            ],
            sliders=[
                dict(
                    active=0,
                    currentvalue={"prefix": "Time: "},
                    pad={"t": 50},
                    steps=[
                        dict(
                            args=[[f"{k}"], {"frame": {"duration": 100, "redraw": True},
                                            "mode": "immediate"}],
                            label=f"{t[k]:.1f}s",
                            method="animate"
                        ) for k in range(0, len(t), max(1, len(t) // 20))
                    ]
                )
            ]
        )
        
        # Add frames for animation
        fig.frames = frames
        
        # Save dashboard
        pyo.plot(fig, filename=save_path, auto_open=False)
        
        print(f"✅ Created temporal network dashboard: {save_path}")
        return save_path
    
    def create_synchronization_3d_plot(self, network_system, trajectory: np.ndarray,
                                     t: np.ndarray, save_path: str = "sync_3d.html") -> str:
        """
        Create 3D visualization of synchronization evolution.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            save_path: Path to save HTML file
            
        Returns:
            Path to saved HTML file
        """
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        # Compute synchronization metrics over time
        sync_data = []
        
        for time_idx in range(len(t)):
            current_state = traj_matrix[time_idx, :, :]
            
            # Order parameter
            if node_dim >= 2:
                phases = np.arctan2(current_state[:, 1], current_state[:, 0])
                order_param = abs(np.mean(np.exp(1j * phases)))
            else:
                order_param = 1 - np.std(current_state[:, 0]) / (np.mean(np.abs(current_state[:, 0])) + 1e-10)
            
            # Global variance (inverse synchronization measure)
            global_var = np.mean(np.var(current_state, axis=0))
            
            # Mean pairwise correlation
            correlations = []
            for i in range(num_nodes):
                for j in range(i+1, num_nodes):
                    # Use sliding window for local correlation
                    window_start = max(0, time_idx - 20)
                    window_end = min(len(t), time_idx + 21)
                    
                    if window_end - window_start > 5:  # Minimum window size
                        corr = np.corrcoef(
                            traj_matrix[window_start:window_end, i, 0],
                            traj_matrix[window_start:window_end, j, 0]
                        )[0, 1]
                        if not np.isnan(corr):
                            correlations.append(corr)
            
            mean_corr = np.mean(correlations) if correlations else 0
            
            sync_data.append({
                'time': t[time_idx],
                'order_parameter': order_param,
                'global_variance': global_var,
                'mean_correlation': mean_corr
            })
        
        # Convert to DataFrame for easier plotting
        df = pd.DataFrame(sync_data)
        
        # Create 3D synchronization plot
        fig = go.Figure()
        
        # 3D trajectory in synchronization space
        fig.add_trace(go.Scatter3d(
            x=df['time'],
            y=df['order_parameter'],
            z=df['mean_correlation'],
            mode='lines+markers',
            marker=dict(
                size=8,
                color=df['global_variance'],
                colorscale='RdYlBu_r',
                showscale=True,
                colorbar=dict(
                    title="Global Variance",
                    x=1.02
                )
            ),
            line=dict(color='blue', width=4),
            name='Synchronization Trajectory',
            hovertemplate=
                '<b>Time:</b> %{x:.2f}s<br>' +
                '<b>Order Parameter:</b> %{y:.3f}<br>' +
                '<b>Mean Correlation:</b> %{z:.3f}<br>' +
                '<b>Global Variance:</b> %{marker.color:.3f}<br>' +
                '<extra></extra>'
        ))
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=f"🎯 Synchronization Evolution: {network_system.name}",
                x=0.5,
                font=dict(size=18)
            ),
            scene=dict(
                xaxis_title="Time (s)",
                yaxis_title="Order Parameter", 
                zaxis_title="Mean Correlation",
                camera=dict(
                    eye=dict(x=1.8, y=1.8, z=1.8)
                ),
                bgcolor='rgba(255,255,255,0.9)'
            ),
            width=1000,
            height=700,
            template=self.theme
        )
        
        # Save plot
        pyo.plot(fig, filename=save_path, auto_open=False)
        
        print(f"✅ Created 3D synchronization plot: {save_path}")
        return save_path
    
    def create_stimulation_response_3d(self, network_system, 
                                     trajectory_control: np.ndarray,
                                     trajectory_stimulated: np.ndarray,
                                     t: np.ndarray, stimulation_protocol,
                                     save_path: str = "stimulation_3d.html") -> str:
        """
        Create 3D visualization of stimulation response.
        
        Args:
            network_system: NetworkSystem object
            trajectory_control: Control trajectory
            trajectory_stimulated: Stimulated trajectory  
            t: Time array
            stimulation_protocol: Stimulation protocol used
            save_path: Path to save HTML file
            
        Returns:
            Path to saved HTML file
        """
        # Prepare data
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        
        traj_ctrl = trajectory_control.reshape(len(t), num_nodes, node_dim)
        traj_stim = trajectory_stimulated.reshape(len(t), num_nodes, node_dim)
        
        # Compute order parameters for both conditions
        order_ctrl = network_system.compute_order_parameter(trajectory_control)
        order_stim = network_system.compute_order_parameter(trajectory_stimulated)
        
        # Create comparative 3D plot
        fig = go.Figure()
        
        # Control trajectory
        fig.add_trace(go.Scatter3d(
            x=t,
            y=order_ctrl,
            z=np.mean(traj_ctrl[:, :, 0], axis=1),  # Mean activity
            mode='lines+markers',
            marker=dict(size=6, color='blue', opacity=0.7),
            line=dict(color='blue', width=4),
            name='Control',
            hovertemplate='<b>Control</b><br>Time: %{x:.2f}s<br>Order: %{y:.3f}<br>Activity: %{z:.3f}<extra></extra>'
        ))
        
        # Stimulated trajectory
        fig.add_trace(go.Scatter3d(
            x=t,
            y=order_stim,
            z=np.mean(traj_stim[:, :, 0], axis=1),  # Mean activity
            mode='lines+markers',
            marker=dict(size=6, color='red', opacity=0.7),
            line=dict(color='red', width=4),
            name='Stimulated',
            hovertemplate='<b>Stimulated</b><br>Time: %{x:.2f}s<br>Order: %{y:.3f}<br>Activity: %{z:.3f}<extra></extra>'
        ))
        
        # Mark stimulation period
        stim_start = stimulation_protocol.start_time
        stim_end = stimulation_protocol.end_time if stimulation_protocol.duration else stim_start + 1
        
        # Add stimulation markers
        stim_times = [stim_start, stim_end]
        for stim_time in stim_times:
            if stim_time <= t[-1]:
                stim_idx = np.argmin(np.abs(t - stim_time))
                
                fig.add_trace(go.Scatter3d(
                    x=[t[stim_idx], t[stim_idx]],
                    y=[0, 1],
                    z=[np.min(np.mean(traj_ctrl, axis=1)), np.max(np.mean(traj_ctrl, axis=1))],
                    mode='lines',
                    line=dict(color='orange', width=8, dash='dash'),
                    name=f'Stimulation {"Start" if stim_time == stim_start else "End"}',
                    showlegend=False
                ))
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=f"⚡ Stimulation Response Analysis: {network_system.name}",
                x=0.5,
                font=dict(size=18)
            ),
            scene=dict(
                xaxis_title="Time (s)",
                yaxis_title="Synchronization (Order Parameter)",
                zaxis_title="Mean Network Activity",
                camera=dict(eye=dict(x=2, y=2, z=1.5)),
                bgcolor='rgba(255,255,255,0.9)'
            ),
            width=1200,
            height=700,
            template=self.theme,
            legend=dict(x=0.7, y=0.9)
        )
        
        # Add stimulation info annotation
        fig.add_annotation(
            text=f"<b>Stimulation Protocol:</b><br>" +
                 f"Type: {stimulation_protocol.__class__.__name__}<br>" +
                 f"Targets: {stimulation_protocol.target_nodes}<br>" +
                 f"Amplitude: {stimulation_protocol.amplitude}<br>" +
                 f"Start: {stim_start:.1f}s",
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            xanchor="left", yanchor="top",
            showarrow=False,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(255,140,0,0.8)",
            borderwidth=2,
            font=dict(size=12)
        )
        
        # Save plot
        pyo.plot(fig, filename=save_path, auto_open=False)
        
        print(f"✅ Created 3D stimulation response: {save_path}")
        return save_path
    
    def _generate_3d_layout(self, graph: nx.Graph, method: str = "spring_3d") -> Dict[int, Tuple[float, float, float]]:
        """Generate 3D positions for network nodes."""
        
        if method == "spring_3d":
            # Use NetworkX 2D spring layout and add Z dimension
            pos_2d = nx.spring_layout(graph, seed=42)
            pos_3d = {}
            
            for node, (x, y) in pos_2d.items():
                # Add Z coordinate based on node degree or random
                z = 0.5 * (graph.degree(node) / max(dict(graph.degree()).values()) - 0.5)
                pos_3d[node] = (x, y, z)
        
        elif method == "sphere":
            # Distribute nodes on sphere surface
            num_nodes = len(graph.nodes())
            pos_3d = {}
            
            for i, node in enumerate(graph.nodes()):
                # Spherical coordinates
                phi = np.arccos(1 - 2 * i / num_nodes)  # Inclination
                theta = np.pi * (1 + 5**0.5) * i  # Azimuth (golden ratio)
                
                # Convert to Cartesian
                x = np.sin(phi) * np.cos(theta)
                y = np.sin(phi) * np.sin(theta) 
                z = np.cos(phi)
                
                pos_3d[node] = (x, y, z)
        
        elif method == "random_3d":
            # Random 3D positions
            np.random.seed(42)
            pos_3d = {}
            
            for node in graph.nodes():
                pos_3d[node] = tuple(np.random.uniform(-1, 1, 3))
        
        else:
            raise ValueError(f"Unknown 3D layout method: {method}")
        
        return pos_3d
    
    def _prepare_node_data(self, network_system, trajectory: Optional[np.ndarray],
                          t: Optional[np.ndarray], time_idx: int,
                          pos_3d: Dict[int, Tuple[float, float, float]]) -> Dict[str, List]:
        """Prepare node data for plotting."""
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        
        # Extract positions
        x_pos = [pos_3d[i][0] for i in range(num_nodes)]
        y_pos = [pos_3d[i][1] for i in range(num_nodes)]
        z_pos = [pos_3d[i][2] for i in range(num_nodes)]
        
        # Default properties
        labels = [str(i) for i in range(num_nodes)]
        sizes = [20] * num_nodes
        colors = [0.5] * num_nodes
        hover_info = [f"Node {i}" for i in range(num_nodes)]
        
        # Dynamic properties if trajectory provided
        if trajectory is not None and t is not None:
            traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
            current_state = traj_matrix[time_idx, :, :]
            
            # Node colors based on activity/phase
            if node_dim >= 2:
                phases = np.arctan2(current_state[:, 1], current_state[:, 0])
                colors = [(p + np.pi) / (2 * np.pi) for p in phases]
                
                # Node sizes based on magnitude
                magnitudes = [np.sqrt(s[0]**2 + s[1]**2) for s in current_state]
                max_mag = max(magnitudes)
                sizes = [15 + 25 * (mag / max_mag) for mag in magnitudes]
            else:
                activities = current_state[:, 0]
                colors = [(a - activities.min()) / (activities.max() - activities.min() + 1e-10) 
                         for a in activities]
                sizes = [15 + 25 * abs(a) / (np.max(np.abs(activities)) + 1e-10) for a in activities]
            
            # Rich hover information
            hover_info = []
            for i in range(num_nodes):
                info = f"<b>Node {i}</b><br>"
                info += f"Time: {t[time_idx]:.3f}s<br>"
                info += f"Position: ({pos_3d[i][0]:.2f}, {pos_3d[i][1]:.2f}, {pos_3d[i][2]:.2f})<br>"
                
                for var_idx, value in enumerate(current_state[i]):
                    info += f"Variable {var_idx}: {value:.4f}<br>"
                
                if node_dim >= 2:
                    phase = np.arctan2(current_state[i, 1], current_state[i, 0])
                    magnitude = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
                    info += f"Phase: {phase:.3f} rad<br>"
                    info += f"Magnitude: {magnitude:.4f}<br>"
                
                info += f"Degree: {network_system.topology.degree(i)}"
                hover_info.append(info)
        
        return {
            'x': x_pos,
            'y': y_pos, 
            'z': z_pos,
            'labels': labels,
            'size': sizes,
            'color': colors,
            'hover_info': hover_info
        }
    
    def _prepare_edge_data(self, network_system, pos_3d: Dict[int, Tuple[float, float, float]],
                          trajectory: Optional[np.ndarray] = None, 
                          t: Optional[np.ndarray] = None, time_idx: int = 0) -> Dict[str, List]:
        """Prepare edge data for plotting."""
        
        coordinates = []
        colors = []
        widths = []
        
        # Default edge properties
        default_color = 'rgba(100,100,100,0.6)'
        default_width = 2
        
        for edge in network_system.topology.edges():
            i, j = edge
            
            # Edge coordinates
            x_coords = [pos_3d[i][0], pos_3d[j][0], None]
            y_coords = [pos_3d[i][1], pos_3d[j][1], None]
            z_coords = [pos_3d[i][2], pos_3d[j][2], None]
            
            coordinates.append({
                'x': x_coords,
                'y': y_coords,
                'z': z_coords
            })
            
            # Dynamic edge properties
            if trajectory is not None and t is not None:
                # Compute synchronization between connected nodes
                node_dim = network_system.node_dim
                traj_matrix = trajectory.reshape(len(t), len(pos_3d), node_dim)
                
                if node_dim >= 2:
                    # Phase synchronization
                    state_i = traj_matrix[time_idx, i, :]
                    state_j = traj_matrix[time_idx, j, :]
                    
                    phase_i = np.arctan2(state_i[1], state_i[0])
                    phase_j = np.arctan2(state_j[1], state_j[0])
                    
                    phase_diff = abs(phase_i - phase_j)
                    phase_diff = min(phase_diff, 2*np.pi - phase_diff)
                    sync_strength = 1 - (phase_diff / np.pi)
                    
                    # Color and width based on synchronization
                    edge_color = f'rgba({255 * (1-sync_strength):.0f}, {100 + 155 * sync_strength:.0f}, {255 * sync_strength:.0f}, 0.7)'
                    edge_width = 1 + 6 * sync_strength
                else:
                    edge_color = default_color
                    edge_width = default_width
            else:
                edge_color = default_color
                edge_width = default_width
            
            colors.append(edge_color)
            widths.append(edge_width)
        
        return {
            'coordinates': coordinates,
            'colors': colors,
            'widths': widths
        }


def create_publication_quality_3d_network(network_system, trajectory: np.ndarray,
                                        t: np.ndarray, save_path: str = "publication_network.html",
                                        title: str = None) -> str:
    """
    Create publication-quality 3D network visualization.
    
    Optimized for papers, presentations, and professional reports.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array  
        save_path: Path to save HTML file
        title: Custom title
        
    Returns:
        Path to saved HTML file
    """
    visualizer = Plotly3DNetworkVisualizer(theme="white")
    
    # Use final time point for stable visualization
    final_time_idx = -1
    
    # Generate clean layout
    pos_3d = visualizer._generate_3d_layout(network_system.topology, "sphere")
    
    # Prepare data with professional styling
    node_data = visualizer._prepare_node_data(network_system, trajectory, t, final_time_idx, pos_3d)
    edge_data = visualizer._prepare_edge_data(network_system, pos_3d, trajectory, t, final_time_idx)
    
    # Create figure with publication settings
    fig = go.Figure()
    
    # Professional node styling
    fig.add_trace(go.Scatter3d(
        x=node_data['x'],
        y=node_data['y'],
        z=node_data['z'],
        mode='markers+text',
        marker=dict(
            size=[s * 1.5 for s in node_data['size']],  # Larger for visibility
            color=node_data['color'],
            colorscale='Plasma',
            showscale=True,
            colorbar=dict(
                title="Node Activity",
                titlefont=dict(size=14),
                thickness=15,
                x=1.05
            ),
            opacity=0.9,
            line=dict(width=3, color='black')
        ),
        text=node_data['labels'],
        textfont=dict(size=14, color='white', family="Arial Black"),
        textposition="middle center",
        hovertext=node_data['hover_info'],
        hoverinfo='text',
        name='Network Nodes'
    ))
    
    # Professional edge styling
    for i, edge_coords in enumerate(edge_data['coordinates']):
        fig.add_trace(go.Scatter3d(
            x=edge_coords['x'],
            y=edge_coords['y'],
            z=edge_coords['z'],
            mode='lines',
            line=dict(
                color=edge_data['colors'][i],
                width=edge_data['widths'][i] * 1.5,  # Thicker for visibility
                opacity=0.8
            ),
            hoverinfo='none',
            showlegend=False
        ))
    
    # Publication-quality layout
    custom_title = title or f"{network_system.name}: Network Dynamics Analysis"
    
    fig.update_layout(
        title=dict(
            text=custom_title,
            x=0.5,
            font=dict(size=24, family="Arial", color='#2E86AB')
        ),
        scene=dict(
            xaxis=dict(
                title="Spatial Dimension X",
                titlefont=dict(size=16),
                showgrid=True,
                gridcolor='rgba(200,200,200,0.4)',
                showbackground=True,
                backgroundcolor='rgba(245,245,245,0.3)',
                showticklabels=False
            ),
            yaxis=dict(
                title="Spatial Dimension Y", 
                titlefont=dict(size=16),
                showgrid=True,
                gridcolor='rgba(200,200,200,0.4)',
                showbackground=True,
                backgroundcolor='rgba(245,245,245,0.3)',
                showticklabels=False
            ),
            zaxis=dict(
                title="Spatial Dimension Z",
                titlefont=dict(size=16),
                showgrid=True,
                gridcolor='rgba(200,200,200,0.4)',
                showbackground=True,
                backgroundcolor='rgba(245,245,245,0.3)',
                showticklabels=False
            ),
            camera=dict(
                eye=dict(x=1.8, y=1.8, z=1.8),
                center=dict(x=0, y=0, z=0)
            ),
            bgcolor='rgba(255,255,255,1.0)',
            aspectmode='cube'
        ),
        width=1000,
        height=800,
        template="simple_white",
        showlegend=False,
        margin=dict(l=0, r=0, t=80, b=0)
    )
    
    # Save with high quality settings
    pyo.plot(fig, filename=save_path, auto_open=False, config={
        'toImageButtonOptions': {
            'format': 'png',
            'filename': 'network_publication',
            'height': 800,
            'width': 1000,
            'scale': 3  # High resolution
        }
    })
    
    print(f"✅ Created publication-quality 3D network: {save_path}")
    return save_path