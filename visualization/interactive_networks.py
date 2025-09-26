"""
Interactive Network Visualization with Pyvis

This module provides stunning interactive network visualizations using pyvis,
perfect for presentations and exploring network dynamics in seizure research.
"""

import numpy as np
import networkx as nx
from pyvis.network import Network
from typing import Dict, List, Tuple, Optional, Any, Union
import colorsys
import json
import os


class InteractiveNetworkVisualizer:
    """
    Create interactive network visualizations for seizure research.
    
    This class generates beautiful, interactive network plots that can be
    embedded in presentations, shared with collaborators, or explored interactively.
    """
    
    def __init__(self, height: str = "600px", width: str = "100%", 
                 bgcolor: str = "#ffffff", font_color: str = "#000000"):
        """
        Initialize interactive network visualizer.
        
        Args:
            height: Height of visualization
            width: Width of visualization  
            bgcolor: Background color
            font_color: Font color for labels
        """
        self.height = height
        self.width = width
        self.bgcolor = bgcolor
        self.font_color = font_color
    
    def create_dynamic_network_plot(self, network_system, trajectory: np.ndarray, 
                                  t: np.ndarray, time_idx: int = -1,
                                  save_path: str = "network_dynamics.html",
                                  show_physics: bool = True) -> str:
        """
        Create interactive network plot with dynamic node states.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory data
            t: Time array
            time_idx: Time index to visualize (-1 for final state)
            save_path: Path to save HTML file
            show_physics: Enable physics simulation for layout
            
        Returns:
            Path to saved HTML file
        """
        # Create pyvis network
        net = Network(height=self.height, width=self.width, 
                     bgcolor=self.bgcolor, font_color=self.font_color,
                     directed=False)
        
        if show_physics:
            net.set_options("""
            var options = {
                "physics": {
                    "forceAtlas2Based": {
                        "gravitationalConstant": -50,
                        "centralGravity": 0.01,
                        "springLength": 100,
                        "springConstant": 0.08
                    },
                    "maxVelocity": 50,
                    "solver": "forceAtlas2Based",
                    "timestep": 0.35,
                    "stabilization": {"iterations": 150}
                }
            }
            """)
        
        # Get network state at specified time
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        
        # Reshape trajectory
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        current_state = traj_matrix[time_idx, :, :]
        
        # Compute synchronization for coloring
        if node_dim >= 2:
            # Phase-based systems
            phases = np.arctan2(current_state[:, 1], current_state[:, 0])
            # Normalize phases to [0, 1] for coloring
            phase_normalized = (phases + np.pi) / (2 * np.pi)
        else:
            # Activity-based systems
            activity = current_state[:, 0]
            phase_normalized = (activity - activity.min()) / (activity.max() - activity.min())
        
        # Add nodes with dynamic properties
        for i in range(num_nodes):
            # Node color based on phase/activity
            hue = phase_normalized[i]
            color = self._hue_to_hex(hue, saturation=0.8, lightness=0.6)
            
            # Node size based on activity magnitude
            if node_dim >= 2:
                magnitude = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
            else:
                magnitude = abs(current_state[i, 0])
            
            size = 20 + 30 * (magnitude / np.max([np.sqrt(s[0]**2 + s[1]**2) if node_dim >= 2 
                                                 else abs(s[0]) for s in current_state]))
            
            # Create rich node information
            node_info = self._create_node_info(i, current_state[i], t[time_idx], network_system)
            
            net.add_node(i, 
                        label=f"Node {i}",
                        color=color,
                        size=size,
                        title=node_info,
                        font={"size": 14, "color": self.font_color})
        
        # Add edges with dynamic properties
        for edge in network_system.topology.edges():
            i, j = edge
            
            # Edge color based on synchronization
            if node_dim >= 2:
                phase_diff = abs(phases[i] - phases[j])
                phase_diff = min(phase_diff, 2*np.pi - phase_diff)  # Circular distance
                sync_strength = 1 - (phase_diff / np.pi)  # 1 = synchronized, 0 = anti-synchronized
            else:
                sync_strength = 1 - abs(current_state[i, 0] - current_state[j, 0]) / \
                               (np.max(current_state[:, 0]) - np.min(current_state[:, 0]) + 1e-10)
            
            # Edge properties
            edge_color = self._sync_to_color(sync_strength)
            edge_width = 2 + 8 * sync_strength
            
            edge_info = f"Synchronization: {sync_strength:.3f}<br>Connection strength: {network_system.coupling_strength}"
            
            net.add_edge(i, j, 
                        color=edge_color,
                        width=edge_width,
                        title=edge_info)
        
        # Add title and time information
        title_html = f"""
        <h2 style='text-align: center; color: {self.font_color};'>
            {network_system.name} - Time: {t[time_idx]:.2f}s
        </h2>
        <p style='text-align: center; color: {self.font_color};'>
            Nodes: {num_nodes} | Coupling: {network_system.coupling_strength} | 
            Simulation Time: {t[-1]:.1f}s
        </p>
        """
        
        # Save the network
        net.save_graph(save_path)
        
        # Add custom HTML header
        self._enhance_html_file(save_path, title_html, network_system, t[time_idx])
        
        return save_path
    
    def create_synchronization_evolution(self, network_system, trajectory: np.ndarray,
                                       t: np.ndarray, save_dir: str = "sync_evolution",
                                       frame_skip: int = 5) -> List[str]:
        """
        Create series of interactive plots showing synchronization evolution.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            save_dir: Directory to save HTML files
            frame_skip: Skip frames for efficiency
            
        Returns:
            List of HTML file paths
        """
        os.makedirs(save_dir, exist_ok=True)
        
        html_files = []
        selected_times = range(0, len(t), frame_skip)
        
        print(f"Creating {len(selected_times)} interactive network frames...")
        
        for i, time_idx in enumerate(selected_times):
            file_name = f"network_t_{t[time_idx]:.2f}.html"
            file_path = os.path.join(save_dir, file_name)
            
            self.create_dynamic_network_plot(
                network_system, trajectory, t, time_idx, file_path, show_physics=False
            )
            html_files.append(file_path)
            
            if i % 10 == 0:
                print(f"  Created frame {i+1}/{len(selected_times)}")
        
        # Create index file
        self._create_index_file(save_dir, html_files, t, selected_times)
        
        print(f"✅ Created interactive synchronization evolution in {save_dir}/")
        return html_files
    
    def _hue_to_hex(self, hue: float, saturation: float = 0.8, lightness: float = 0.6) -> str:
        """Convert hue to hex color."""
        rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
        return '#{:02x}{:02x}{:02x}'.format(
            int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
        )
    
    def _sync_to_color(self, sync_strength: float) -> str:
        """Convert synchronization strength to color."""
        # Blue (low sync) to Red (high sync)
        hue = (1 - sync_strength) * 0.67  # 0.67 = blue, 0 = red
        return self._hue_to_hex(hue, saturation=0.8, lightness=0.5)
    
    def _create_node_info(self, node_id: int, state: np.ndarray, time: float, 
                         network_system) -> str:
        """Create rich HTML tooltip for nodes."""
        info = f"""
        <b>Node {node_id}</b><br>
        Time: {time:.3f}s<br>
        <hr>
        <b>State Variables:</b><br>
        """
        
        for i, value in enumerate(state):
            info += f"  Variable {i}: {value:.4f}<br>"
        
        if len(state) >= 2:
            phase = np.arctan2(state[1], state[0])
            magnitude = np.sqrt(state[0]**2 + state[1]**2)
            info += f"<br><b>Phase:</b> {phase:.3f} rad<br>"
            info += f"<b>Magnitude:</b> {magnitude:.4f}<br>"
        
        info += f"<br><b>Network Properties:</b><br>"
        info += f"  Degree: {network_system.topology.degree(node_id)}<br>"
        info += f"  Coupling: {network_system.coupling_strength}<br>"
        
        return info
    
    def _enhance_html_file(self, file_path: str, title_html: str, 
                          network_system, current_time: float) -> None:
        """Add custom styling and information to HTML file."""
        
        # Read the generated HTML
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Custom CSS for better styling
        custom_css = """
        <style>
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            }
            .header {
                text-align: center;
                margin-bottom: 20px;
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            .network-container {
                background: white;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                overflow: hidden;
            }
        </style>
        """
        
        # Insert custom header
        header_section = f"""
        <div class="header">
            {title_html}
            <div style="margin-top: 10px; font-size: 14px; color: #666;">
                <strong>Instructions:</strong> 
                Drag nodes to explore • Scroll to zoom • Click nodes for details • 
                Hover over edges to see connections
            </div>
        </div>
        <div class="network-container">
        """
        
        # Modify the HTML
        modified_content = content.replace('<body>', f'<body>{custom_css}{header_section}')
        modified_content = modified_content.replace('</body>', '</div></body>')
        
        # Write back
        with open(file_path, 'w') as f:
            f.write(modified_content)
    
    def _create_index_file(self, save_dir: str, html_files: List[str], 
                          t: np.ndarray, selected_times: range) -> None:
        """Create index file for browsing all time points."""
        
        index_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>NetworkDynamics - Synchronization Evolution</title>
            <style>
                body {{ 
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background: white;
                    padding: 30px;
                    border-radius: 15px;
                    box-shadow: 0 8px 25px rgba(0,0,0,0.1);
                }}
                .grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin-top: 30px;
                }}
                .time-link {{
                    display: block;
                    padding: 20px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    text-decoration: none;
                    border-radius: 10px;
                    text-align: center;
                    font-weight: bold;
                    transition: transform 0.3s ease;
                    box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                }}
                .time-link:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
                }}
                h1 {{ 
                    text-align: center; 
                    color: #333;
                    margin-bottom: 10px;
                }}
                .subtitle {{
                    text-align: center;
                    color: #666;
                    margin-bottom: 30px;
                    font-size: 18px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🧠 NetworkDynamics: Synchronization Evolution</h1>
                <div class="subtitle">
                    Interactive exploration of network dynamics over time<br>
                    <strong>Total simulation:</strong> {t[-1]:.1f} seconds | 
                    <strong>Frames:</strong> {len(selected_times)} | 
                    <strong>Network:</strong> {len(t)} time points
                </div>
                
                <div class="grid">
        """
        
        for i, time_idx in enumerate(selected_times):
            file_name = os.path.basename(html_files[i])
            time_value = t[time_idx]
            
            index_html += f"""
                    <a href="{file_name}" class="time-link">
                        ⏱️ Time: {time_value:.2f}s<br>
                        <small>Frame {i+1}/{len(selected_times)}</small>
                    </a>
            """
        
        index_html += """
                </div>
                
                <div style="margin-top: 40px; padding: 20px; background: #f8f9fa; border-radius: 10px;">
                    <h3>🎯 How to Explore:</h3>
                    <ul>
                        <li><strong>Click any time point</strong> to see the interactive network at that moment</li>
                        <li><strong>Drag nodes</strong> in the network to explore connections</li>
                        <li><strong>Hover over nodes</strong> to see detailed state information</li>
                        <li><strong>Use mouse wheel</strong> to zoom in/out</li>
                        <li><strong>Watch for color changes</strong> indicating synchronization patterns</li>
                    </ul>
                </div>
            </div>
        </body>
        </html>
        """
        
        index_path = os.path.join(save_dir, "index.html")
        with open(index_path, 'w') as f:
            f.write(index_html)
        
        print(f"✅ Created navigation index: {index_path}")


def create_seizure_propagation_visualization(network_system, trajectory: np.ndarray,
                                           t: np.ndarray, seizure_onset_time: float,
                                           save_path: str = "seizure_propagation.html") -> str:
    """
    Create specialized visualization for seizure propagation analysis.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        seizure_onset_time: When seizure begins
        save_path: Path to save HTML file
        
    Returns:
        Path to saved HTML file
    """
    visualizer = InteractiveNetworkVisualizer(height="700px")
    
    # Find time index closest to seizure onset
    onset_idx = np.argmin(np.abs(t - seizure_onset_time))
    
    # Create visualization at seizure onset
    return visualizer.create_dynamic_network_plot(
        network_system, trajectory, t, onset_idx, save_path, show_physics=True
    )


def create_stimulation_response_visualization(network_system, 
                                            trajectory_control: np.ndarray,
                                            trajectory_stimulated: np.ndarray,
                                            t: np.ndarray, stimulation_protocol,
                                            save_dir: str = "stimulation_response") -> Dict[str, str]:
    """
    Create comparative visualization of stimulation response.
    
    Args:
        network_system: NetworkSystem object
        trajectory_control: Control trajectory (no stimulation)
        trajectory_stimulated: Stimulated trajectory
        t: Time array
        stimulation_protocol: Applied stimulation protocol
        save_dir: Directory to save files
        
    Returns:
        Dictionary with paths to control and stimulated visualizations
    """
    os.makedirs(save_dir, exist_ok=True)
    visualizer = InteractiveNetworkVisualizer()
    
    # Find stimulation time index
    stim_idx = np.argmin(np.abs(t - stimulation_protocol.start_time))
    
    # Create control visualization
    control_path = visualizer.create_dynamic_network_plot(
        network_system, trajectory_control, t, stim_idx,
        os.path.join(save_dir, "control_network.html"), show_physics=False
    )
    
    # Create stimulated visualization
    stimulated_path = visualizer.create_dynamic_network_plot(
        network_system, trajectory_stimulated, t, stim_idx,
        os.path.join(save_dir, "stimulated_network.html"), show_physics=False
    )
    
    # Create comparison index
    comparison_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Stimulation Response Comparison</title>
        <style>
            body {{ 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            }}
            .container {{
                max-width: 1400px;
                margin: 0 auto;
                background: white;
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            }}
            .comparison-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 30px;
                margin-top: 30px;
            }}
            .network-frame {{
                border: 2px solid #ddd;
                border-radius: 10px;
                overflow: hidden;
                height: 600px;
            }}
            .frame-title {{
                background: #f8f9fa;
                padding: 15px;
                font-weight: bold;
                text-align: center;
                border-bottom: 2px solid #ddd;
            }}
            .frame-content {{
                height: calc(100% - 60px);
            }}
            h1 {{ text-align: center; color: #333; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧠 Stimulation Response Analysis</h1>
            <p style="text-align: center; font-size: 18px; color: #666;">
                <strong>Network:</strong> {network_system.name} | 
                <strong>Stimulation:</strong> {stimulation_protocol.__class__.__name__} | 
                <strong>Time:</strong> {t[stim_idx]:.2f}s
            </p>
            
            <div class="comparison-grid">
                <div class="network-frame">
                    <div class="frame-title">🔵 Control Network (No Stimulation)</div>
                    <iframe src="control_network.html" class="frame-content" width="100%" height="100%" frameborder="0"></iframe>
                </div>
                
                <div class="network-frame">
                    <div class="frame-title">🔴 Stimulated Network</div>
                    <iframe src="stimulated_network.html" class="frame-content" width="100%" height="100%" frameborder="0"></iframe>
                </div>
            </div>
            
            <div style="margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 10px;">
                <h3>📊 Stimulation Protocol Details:</h3>
                <p><strong>Target Nodes:</strong> {stimulation_protocol.target_nodes}</p>
                <p><strong>Amplitude:</strong> {stimulation_protocol.amplitude}</p>
                <p><strong>Start Time:</strong> {stimulation_protocol.start_time}s</p>
                <p><strong>Duration:</strong> {stimulation_protocol.duration}s</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    comparison_path = os.path.join(save_dir, "comparison.html")
    with open(comparison_path, 'w') as f:
        f.write(comparison_html)
    
    print(f"✅ Created stimulation comparison: {comparison_path}")
    
    return {
        'control': control_path,
        'stimulated': stimulated_path,
        'comparison': comparison_path
    }
    
    def _create_index_file(self, save_dir: str, html_files: List[str], 
                          t: np.ndarray, selected_times: range) -> None:
        """Create navigation index for time series."""
        # Implementation from previous method
        pass


# Convenience functions for quick visualization
def quick_interactive_network(network_system, trajectory: np.ndarray = None, 
                            t: np.ndarray = None, save_path: str = "quick_network.html") -> str:
    """
    Quickly create an interactive network visualization.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Optional trajectory data
        t: Optional time array
        save_path: Where to save the HTML file
        
    Returns:
        Path to saved HTML file
    """
    visualizer = InteractiveNetworkVisualizer()
    
    if trajectory is not None and t is not None:
        return visualizer.create_dynamic_network_plot(network_system, trajectory, t, -1, save_path)
    else:
        # Static network visualization
        net = Network(height="600px", width="100%", bgcolor="#ffffff")
        
        # Add nodes
        for i in range(network_system.num_nodes):
            net.add_node(i, label=f"Node {i}", color="#97c2fc", size=25)
        
        # Add edges
        for edge in network_system.topology.edges():
            net.add_edge(edge[0], edge[1], color="#848484", width=2)
        
        net.save_graph(save_path)
        return save_path


def create_presentation_network(network_system, title: str = "Network Topology",
                              save_path: str = "presentation_network.html") -> str:
    """
    Create a clean, presentation-ready interactive network.
    
    Perfect for slides, papers, and demonstrations.
    """
    net = Network(height="600px", width="100%", bgcolor="#ffffff", 
                 font_color="#000000")
    
    # Professional styling
    net.set_options("""
    var options = {
        "physics": {
            "enabled": true,
            "stabilization": {"iterations": 100},
            "barnesHut": {
                "gravitationalConstant": -2000,
                "centralGravity": 0.3,
                "springLength": 95,
                "springConstant": 0.04,
                "damping": 0.09
            }
        },
        "nodes": {
            "borderWidth": 3,
            "borderWidthSelected": 5,
            "font": {"size": 16, "face": "arial", "color": "#000000"},
            "shadow": true
        },
        "edges": {
            "color": {"color": "#848484", "highlight": "#FF6B6B"},
            "width": 3,
            "shadow": true,
            "smooth": {"type": "continuous"}
        }
    }
    """)
    
    # Add nodes with professional styling
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD", "#98D8C8"]
    
    for i in range(network_system.num_nodes):
        color = colors[i % len(colors)]
        net.add_node(i, 
                    label=f"{i}",
                    color=color,
                    size=30,
                    font={"size": 16, "color": "#ffffff"},
                    title=f"Node {i}<br>Degree: {network_system.topology.degree(i)}")
    
    # Add edges
    for edge in network_system.topology.edges():
        net.add_edge(edge[0], edge[1], color="#848484", width=3)
    
    # Save with custom title
    net.save_graph(save_path)
    
    # Enhance for presentations
    with open(save_path, 'r') as f:
        content = f.read()
    
    presentation_header = f"""
    <style>
        body {{
            background: white;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }}
        .title {{
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            margin: 20px 0;
            color: #333;
        }}
    </style>
    <div class="title">{title}</div>
    """
    
    enhanced_content = content.replace('<body>', f'<body>{presentation_header}')
    
    with open(save_path, 'w') as f:
        f.write(enhanced_content)
    
    print(f"✅ Created presentation network: {save_path}")
    return save_path