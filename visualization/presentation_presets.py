"""
Presentation-Ready Visualization Presets

This module provides pre-configured visualization functions optimized for
different presentation contexts: papers, talks, posters, and demos.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Any, Union
import os
from pathlib import Path

from .interactive_networks import InteractiveNetworkVisualizer, create_presentation_network
from .plotly_networks import Plotly3DNetworkVisualizer, create_publication_quality_3d_network
from .video_generator import NetworkVideoGenerator
from .gephi_export import GephiExporter


class PresentationSuite:
    """
    Complete suite of presentation-ready visualizations for seizure research.
    
    This class provides one-click generation of all visualization types
    needed for research presentations, papers, and demos.
    """
    
    def __init__(self, output_base_dir: str = "presentation_outputs"):
        """
        Initialize presentation suite.
        
        Args:
            output_base_dir: Base directory for all presentation outputs
        """
        self.output_dir = Path(output_base_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for different output types
        (self.output_dir / "figures").mkdir(exist_ok=True)
        (self.output_dir / "interactive").mkdir(exist_ok=True)
        (self.output_dir / "videos").mkdir(exist_ok=True)
        (self.output_dir / "gephi").mkdir(exist_ok=True)
    
    def create_paper_figure_set(self, network_system, trajectory: np.ndarray,
                              t: np.ndarray, stimulation_protocol = None,
                              figure_prefix: str = "paper") -> Dict[str, str]:
        """
        Create complete figure set for academic papers.
        
        Generates high-resolution, publication-quality figures following
        academic standards for network neuroscience papers.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            stimulation_protocol: Optional stimulation protocol
            figure_prefix: Prefix for figure filenames
            
        Returns:
            Dictionary with paths to all generated figures
        """
        print(f"📄 Creating academic paper figure set...")
        
        figures = {}
        
        # Figure 1: Network topology and properties (static, high-res)
        fig1_path = self.output_dir / "figures" / f"{figure_prefix}_01_network_topology.png"
        
        plt.style.use('seaborn-v0_8-paper')
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # A) Network topology
        pos = nx.spring_layout(network_system.topology, seed=42)
        nx.draw(network_system.topology, pos, ax=ax1,
               node_color='#4ECDC4', node_size=300, edge_color='gray',
               with_labels=True, font_size=8, font_weight='bold')
        ax1.set_title('A) Network Topology', fontsize=12, fontweight='bold')
        
        # B) Degree distribution
        degrees = [d for n, d in network_system.topology.degree()]
        ax2.hist(degrees, bins=10, alpha=0.7, color='#FF6B6B', edgecolor='black')
        ax2.set_xlabel('Node Degree')
        ax2.set_ylabel('Frequency')
        ax2.set_title('B) Degree Distribution', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # C) Synchronization over time
        order_param = network_system.compute_order_parameter(trajectory)
        ax3.plot(t, order_param, linewidth=2, color='#2E86AB')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Order Parameter')
        ax3.set_title('C) Synchronization Evolution', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        if stimulation_protocol:
            ax3.axvspan(stimulation_protocol.start_time, stimulation_protocol.end_time,
                       alpha=0.2, color='red', label='Stimulation')
            ax3.legend()
        
        # D) Node activity heatmap
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        activity_data = traj_matrix[:, :, 0].T
        im = ax4.imshow(activity_data, aspect='auto', cmap='viridis',
                       extent=[t[0], t[-1], 0, num_nodes-1])
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Node Index')
        ax4.set_title('D) Network Activity', fontsize=12, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax4)
        cbar.set_label('Activity Level')
        
        plt.tight_layout()
        plt.savefig(fig1_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        figures['topology_and_dynamics'] = str(fig1_path)
        
        # Figure 2: Phase space analysis (if applicable)
        if node_dim >= 2:
            fig2_path = self.output_dir / "figures" / f"{figure_prefix}_02_phase_space.png"
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for i in range(min(num_nodes, 6)):  # Show first 6 nodes
                ax = axes[i]
                node_traj = traj_matrix[:, i, :]
                
                ax.plot(node_traj[:, 0], node_traj[:, 1], alpha=0.7, linewidth=1.5)
                ax.plot(node_traj[0, 0], node_traj[0, 1], 'go', markersize=8, label='Start')
                ax.plot(node_traj[-1, 0], node_traj[-1, 1], 'ro', markersize=8, label='End')
                ax.set_xlabel('Variable 1')
                ax.set_ylabel('Variable 2')
                ax.set_title(f'Node {i}', fontweight='bold')
                ax.grid(True, alpha=0.3)
                if i == 0:
                    ax.legend()
            
            # Hide empty subplots
            for i in range(min(num_nodes, 6), len(axes)):
                axes[i].set_visible(False)
            
            plt.suptitle('Phase Space Analysis', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(fig2_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            figures['phase_space'] = str(fig2_path)
        
        # Figure 3: 3D interactive network (publication quality)
        fig3_path = self.output_dir / "interactive" / f"{figure_prefix}_3d_network.html"
        figures['3d_network'] = create_publication_quality_3d_network(
            network_system, trajectory, t, fig3_path, 
            title=f"{network_system.name}: 3D Network Analysis"
        )
        
        print(f"✅ Created academic paper figures in {self.output_dir / 'figures'}")
        return figures
    
    def create_presentation_slide_set(self, network_system, trajectory: np.ndarray,
                                    t: np.ndarray, stimulation_protocol = None,
                                    slide_prefix: str = "slide") -> Dict[str, str]:
        """
        Create slide-ready visualizations for research presentations.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            stimulation_protocol: Optional stimulation protocol
            slide_prefix: Prefix for slide filenames
            
        Returns:
            Dictionary with paths to slide-ready visualizations
        """
        print(f"🎭 Creating presentation slide set...")
        
        slides = {}
        
        # Slide 1: Clean network topology (title slide background)
        slide1_path = self.output_dir / "figures" / f"{slide_prefix}_01_title_network.png"
        
        plt.style.use('seaborn-v0_8-talk')
        fig, ax = plt.subplots(figsize=(16, 9), facecolor='white')  # 16:9 for slides
        
        pos = nx.spring_layout(network_system.topology, seed=42)
        
        # Beautiful color scheme
        node_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
        colors = [node_colors[i % len(node_colors)] for i in range(network_system.num_nodes)]
        
        nx.draw(network_system.topology, pos, ax=ax,
               node_color=colors, node_size=800, edge_color='#B0B0B0',
               with_labels=True, font_size=14, font_weight='bold', font_color='white',
               edge_width=3, alpha=0.9)
        
        ax.set_title(f'{network_system.name}\\n{network_system.num_nodes} Nodes, {network_system.topology.number_of_edges()} Connections',
                    fontsize=24, fontweight='bold', color='#2E86AB', pad=30)
        
        # Remove axes for clean look
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(slide1_path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        
        slides['title_network'] = str(slide1_path)
        
        # Slide 2: Dynamic synchronization (animated concept)
        slide2_path = self.output_dir / "figures" / f"{slide_prefix}_02_synchronization.png"
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Left: Network with sync coloring
        order_param = network_system.compute_order_parameter(trajectory)
        final_state = trajectory.reshape(len(t), network_system.num_nodes, network_system.node_dim)[-1]
        
        if network_system.node_dim >= 2:
            phases = np.arctan2(final_state[:, 1], final_state[:, 0])
            sync_colors = plt.cm.hsv((phases + np.pi) / (2 * np.pi))
        else:
            activities = final_state[:, 0]
            sync_colors = plt.cm.viridis((activities - activities.min()) / (activities.max() - activities.min()))
        
        nx.draw(network_system.topology, pos, ax=ax1,
               node_color=sync_colors, node_size=600, edge_color='gray',
               with_labels=True, font_size=12, font_weight='bold', font_color='white')
        ax1.set_title('Network Synchronization State', fontsize=16, fontweight='bold')
        ax1.axis('off')
        
        # Right: Order parameter evolution
        ax2.plot(t, order_param, linewidth=4, color='#FF6B6B')
        ax2.fill_between(t, 0, order_param, alpha=0.3, color='#FF6B6B')
        ax2.set_xlabel('Time (s)', fontsize=14)
        ax2.set_ylabel('Synchronization Level', fontsize=14)
        ax2.set_title('Synchronization Evolution', fontsize=16, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1)
        
        if stimulation_protocol:
            ax2.axvspan(stimulation_protocol.start_time, stimulation_protocol.end_time,
                       alpha=0.3, color='orange', label='Stimulation Period')
            ax2.legend(fontsize=12)
        
        plt.tight_layout()
        plt.savefig(slide2_path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        
        slides['synchronization'] = str(slide2_path)
        
        # Slide 3: Interactive network (for live demos)
        slide3_path = self.output_dir / "interactive" / f"{slide_prefix}_03_interactive.html"
        slides['interactive'] = create_presentation_network(
            network_system, f"🧠 {network_system.name}: Interactive Exploration", slide3_path
        )
        
        print(f"✅ Created presentation slides in {self.output_dir}")
        return slides
    
    def create_demo_package(self, network_system, trajectory: np.ndarray,
                          t: np.ndarray, stimulation_protocol = None,
                          package_name: str = "demo") -> Dict[str, Any]:
        """
        Create complete demo package for seizure research presentations.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            stimulation_protocol: Optional stimulation protocol
            package_name: Name for demo package
            
        Returns:
            Dictionary with all demo materials
        """
        print(f"🎪 Creating complete demo package...")
        
        demo_dir = self.output_dir / package_name
        demo_dir.mkdir(exist_ok=True)
        
        demo_package = {}
        
        # 1. Static figures for slides
        paper_figures = self.create_paper_figure_set(
            network_system, trajectory, t, stimulation_protocol, f"{package_name}_figure"
        )
        demo_package['paper_figures'] = paper_figures
        
        # 2. Interactive exploration
        interactive_path = demo_dir / "interactive_demo.html"
        visualizer = InteractiveNetworkVisualizer(height="700px")
        demo_package['interactive'] = visualizer.create_dynamic_network_plot(
            network_system, trajectory, t, -1, str(interactive_path), show_physics=True
        )
        
        # 3. 3D visualization for impact
        viz_3d = Plotly3DNetworkVisualizer(theme="presentation")
        demo_package['3d_network'] = viz_3d.create_3d_network_plot(
            network_system, trajectory, t, -1, "sphere", str(demo_dir / "3d_demo.html")
        )
        
        # 4. Video for dynamic demonstration
        video_gen = NetworkVideoGenerator(style="presentation", fps=30, dpi=150)
        demo_package['evolution_video'] = video_gen.create_network_evolution_video(
            network_system, trajectory, t, str(demo_dir / "network_evolution.mp4"),
            frame_skip=2, show_trails=True, stimulation_protocol=stimulation_protocol
        )
        
        # 5. Gephi export for detailed analysis
        gephi_exporter = GephiExporter(str(demo_dir / "gephi"))
        demo_package['gephi_files'] = gephi_exporter.export_static_network(
            network_system, trajectory, t, -1, "demo_network"
        )
        
        # 6. Create demo index page
        demo_package['index'] = self._create_demo_index(demo_dir, demo_package, network_system)
        
        print(f"✅ Created complete demo package in {demo_dir}")
        return demo_package
    
    def create_seizure_research_presentation(self, network_system, trajectory: np.ndarray,
                                           t: np.ndarray, seizure_onset_time: float,
                                           stimulation_protocol = None) -> Dict[str, str]:
        """
        Create comprehensive seizure research presentation materials.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            seizure_onset_time: When seizure begins
            stimulation_protocol: Optional stimulation protocol
            
        Returns:
            Dictionary with all presentation materials
        """
        print(f"🧠 Creating seizure research presentation...")
        
        seizure_dir = self.output_dir / "seizure_presentation"
        seizure_dir.mkdir(exist_ok=True)
        
        materials = {}
        
        # 1. Seizure propagation video
        video_gen = NetworkVideoGenerator(style="scientific", fps=24, dpi=200)
        materials['seizure_video'] = video_gen.create_seizure_propagation_video(
            network_system, trajectory, t, seizure_onset_time,
            str(seizure_dir / "seizure_propagation.mp4")
        )
        
        # 2. Interactive seizure exploration
        from .interactive_networks import create_seizure_propagation_visualization
        materials['interactive_seizure'] = create_seizure_propagation_visualization(
            network_system, trajectory, t, seizure_onset_time,
            str(seizure_dir / "interactive_seizure.html")
        )
        
        # 3. Publication-quality 3D visualization
        materials['3d_seizure'] = create_publication_quality_3d_network(
            network_system, trajectory, t, str(seizure_dir / "3d_seizure_network.html"),
            title="Seizure Network Dynamics: 3D Analysis"
        )
        
        # 4. Stimulation comparison (if provided)
        if stimulation_protocol:
            # This would require control trajectory - placeholder for now
            materials['stimulation_analysis'] = "Stimulation analysis ready for control comparison"
        
        # 5. Gephi export for detailed analysis
        gephi_exporter = GephiExporter(str(seizure_dir / "gephi"))
        materials['gephi_seizure'] = gephi_exporter.export_static_network(
            network_system, trajectory, t, -1, "seizure_network"
        )
        
        print(f"✅ Created seizure research presentation in {seizure_dir}")
        return materials
    
    def _create_demo_index(self, demo_dir: Path, demo_package: Dict,
                          network_system) -> str:
        """Create beautiful index page for demo package."""
        
        index_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>NetworkDynamics Demo: {network_system.name}</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background: rgba(255,255,255,0.95);
                    padding: 40px;
                    border-radius: 20px;
                    box-shadow: 0 20px 40px rgba(0,0,0,0.2);
                    color: #333;
                }}
                .header {{
                    text-align: center;
                    margin-bottom: 40px;
                }}
                .demo-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                    gap: 30px;
                    margin-top: 40px;
                }}
                .demo-card {{
                    background: white;
                    padding: 30px;
                    border-radius: 15px;
                    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                    text-align: center;
                    transition: transform 0.3s ease, box-shadow 0.3s ease;
                }}
                .demo-card:hover {{
                    transform: translateY(-10px);
                    box-shadow: 0 20px 40px rgba(0,0,0,0.2);
                }}
                .demo-link {{
                    display: inline-block;
                    padding: 15px 30px;
                    background: linear-gradient(135deg, #FF6B6B 0%, #4ECDC4 100%);
                    color: white;
                    text-decoration: none;
                    border-radius: 10px;
                    font-weight: bold;
                    margin-top: 20px;
                    transition: transform 0.3s ease;
                }}
                .demo-link:hover {{
                    transform: scale(1.05);
                }}
                .emoji {{
                    font-size: 48px;
                    margin-bottom: 20px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🧠 NetworkDynamics Research Demo</h1>
                    <h2>{network_system.name}</h2>
                    <p style="font-size: 18px; color: #666;">
                        Comprehensive seizure network dynamics analysis and visualization
                    </p>
                </div>
                
                <div class="demo-grid">
                    <div class="demo-card">
                        <div class="emoji">📊</div>
                        <h3>Static Analysis</h3>
                        <p>High-resolution figures for papers and detailed analysis</p>
                        <a href="figures/" class="demo-link">View Figures</a>
                    </div>
                    
                    <div class="demo-card">
                        <div class="emoji">🎮</div>
                        <h3>Interactive Exploration</h3>
                        <p>Dynamic network exploration with real-time interaction</p>
                        <a href="interactive_demo.html" class="demo-link">Explore Network</a>
                    </div>
                    
                    <div class="demo-card">
                        <div class="emoji">🌐</div>
                        <h3>3D Visualization</h3>
                        <p>Immersive 3D network analysis with spatial relationships</p>
                        <a href="3d_demo.html" class="demo-link">Enter 3D Mode</a>
                    </div>
                    
                    <div class="demo-card">
                        <div class="emoji">🎬</div>
                        <h3>Dynamic Videos</h3>
                        <p>Time-lapse evolution videos for presentations</p>
                        <a href="network_evolution.mp4" class="demo-link">Watch Evolution</a>
                    </div>
                    
                    <div class="demo-card">
                        <div class="emoji">🔬</div>
                        <h3>Gephi Analysis</h3>
                        <p>Professional network analysis with industry-standard tools</p>
                        <a href="gephi/" class="demo-link">Advanced Analysis</a>
                    </div>
                </div>
                
                <div style="margin-top: 50px; padding: 30px; background: #f8f9fa; border-radius: 15px; text-align: center;">
                    <h3>🎯 Network Properties</h3>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-top: 20px;">
                        <div><strong>Nodes:</strong> {network_system.num_nodes}</div>
                        <div><strong>Edges:</strong> {network_system.topology.number_of_edges()}</div>
                        <div><strong>Coupling:</strong> {network_system.coupling_strength}</div>
                        <div><strong>Dimension:</strong> {network_system.total_dim}D</div>
                    </div>
                </div>
                
                <div style="text-align: center; margin-top: 30px; color: #666;">
                    <p>Generated by <strong>NetworkDynamics</strong> - Advanced Network Seizure Modeling Framework</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        index_path = demo_dir / "index.html"
        with open(index_path, 'w') as f:
            f.write(index_html)
        
        return str(index_path)


# Convenience functions for quick preset generation
def create_paper_ready_figures(network_system, trajectory: np.ndarray, t: np.ndarray,
                             output_dir: str = "paper_figures") -> Dict[str, str]:
    """
    One-click generation of all figures needed for academic papers.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        output_dir: Where to save figures
        
    Returns:
        Dictionary with paths to all generated figures
    """
    suite = PresentationSuite(output_dir)
    return suite.create_paper_figure_set(network_system, trajectory, t)


def create_presentation_package(network_system, trajectory: np.ndarray, t: np.ndarray,
                              package_name: str = "presentation") -> str:
    """
    Create complete presentation package ready for research talks.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        package_name: Name for presentation package
        
    Returns:
        Path to presentation index page
    """
    suite = PresentationSuite()
    package = suite.create_demo_package(network_system, trajectory, t, None, package_name)
    return package['index']


def create_seizure_research_demo(network_system, trajectory: np.ndarray, t: np.ndarray,
                               seizure_onset_time: float) -> Dict[str, str]:
    """
    Create comprehensive seizure research demonstration.
    
    Perfect for showcasing seizure network research to clinical collaborators.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        seizure_onset_time: When seizure begins
        
    Returns:
        Dictionary with all demo materials
    """
    suite = PresentationSuite()
    return suite.create_seizure_research_presentation(
        network_system, trajectory, t, seizure_onset_time
    )