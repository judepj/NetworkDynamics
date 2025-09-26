"""
NetworkDynamics Visualization Module

Cutting-edge visualization tools for network dynamics and seizure research.
Includes static plots, interactive visualizations, 3D networks, animations,
and professional export capabilities.
"""

# Static plotting (matplotlib-based)
from .network_plotters import (
    plot_network_topology,
    plot_network_dynamics,
    plot_synchronization_analysis,
    plot_stimulation_response,
    create_network_animation,
    plot_phase_space_network,
    plot_connectivity_analysis
)

# Interactive visualizations (pyvis-based)
from .interactive_networks import (
    InteractiveNetworkVisualizer,
    quick_interactive_network,
    create_seizure_propagation_visualization,
    create_stimulation_response_visualization,
    create_presentation_network
)

# 3D visualizations (plotly-based)
from .plotly_networks import (
    Plotly3DNetworkVisualizer,
    create_publication_quality_3d_network
)

# Video and animation generation
from .video_generator import (
    NetworkVideoGenerator,
    quick_network_video,
    create_seizure_research_video
)

# Professional export tools
from .gephi_export import (
    GephiExporter,
    export_for_gephi,
    create_gephi_tutorial
)

__all__ = [
    # Static plotting
    'plot_network_topology',
    'plot_network_dynamics', 
    'plot_synchronization_analysis',
    'plot_stimulation_response',
    'create_network_animation',
    'plot_phase_space_network',
    'plot_connectivity_analysis',
    
    # Interactive visualization
    'InteractiveNetworkVisualizer',
    'quick_interactive_network',
    'create_seizure_propagation_visualization',
    'create_stimulation_response_visualization',
    'create_presentation_network',
    
    # 3D visualization
    'Plotly3DNetworkVisualizer',
    'create_publication_quality_3d_network',
    
    # Video generation
    'NetworkVideoGenerator',
    'quick_network_video',
    'create_seizure_research_video',
    
    # Professional export
    'GephiExporter',
    'export_for_gephi',
    'create_gephi_tutorial'
]

# Convenience function for quick visualization selection
def create_visualization(network_system, trajectory, t, viz_type: str = "interactive", **kwargs):
    """
    Create visualization with automatic format selection.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        viz_type: 'static', 'interactive', '3d', 'video', 'gephi'
        **kwargs: Additional parameters for specific visualization types
        
    Returns:
        Path to saved visualization or plot display
    """
    if viz_type == "static":
        return plot_network_topology(network_system, **kwargs)
    
    elif viz_type == "interactive":
        return quick_interactive_network(network_system, trajectory, t, **kwargs)
    
    elif viz_type == "3d":
        visualizer = Plotly3DNetworkVisualizer()
        return visualizer.create_3d_network_plot(network_system, trajectory, t, **kwargs)
    
    elif viz_type == "video":
        return quick_network_video(network_system, trajectory, t, **kwargs)
    
    elif viz_type == "gephi":
        return export_for_gephi(network_system, trajectory, t, **kwargs)
    
    else:
        raise ValueError(f"Unknown visualization type: {viz_type}")

# Set default style for all visualizations
VISUALIZATION_STYLES = {
    'scientific': {
        'colors': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'],
        'background': 'white',
        'grid': True,
        'dpi': 150
    },
    'presentation': {
        'colors': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'],
        'background': '#f8f9fa',
        'grid': True,
        'dpi': 200
    },
    'publication': {
        'colors': ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#592E83'],
        'background': 'white',
        'grid': False,
        'dpi': 300
    }
}