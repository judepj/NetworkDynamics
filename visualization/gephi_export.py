"""
Gephi Export and Professional Network Analysis

This module provides export functionality for Gephi - the leading network
analysis and visualization platform. Perfect for advanced network analysis
and creating publication-quality network visualizations.
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Tuple, Optional, Any, Union
import json
import os
from pathlib import Path


class GephiExporter:
    """
    Export NetworkDynamics data to Gephi for professional network analysis.
    
    Gephi is the industry standard for network visualization and analysis,
    perfect for creating stunning visualizations for papers and presentations.
    """
    
    def __init__(self, output_dir: str = "gephi_exports"):
        """
        Initialize Gephi exporter.
        
        Args:
            output_dir: Directory to save Gephi files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def export_static_network(self, network_system, trajectory: np.ndarray = None,
                            t: np.ndarray = None, time_idx: int = -1,
                            export_name: str = "network") -> Dict[str, str]:
        """
        Export static network snapshot to Gephi format.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Optional trajectory for dynamic node attributes
            t: Time array
            time_idx: Time index to export
            export_name: Base name for exported files
            
        Returns:
            Dictionary with paths to nodes and edges CSV files
        """
        print(f"📊 Exporting static network to Gephi format...")
        
        # Prepare nodes data
        nodes_data = self._prepare_nodes_data(network_system, trajectory, t, time_idx)
        edges_data = self._prepare_edges_data(network_system, trajectory, t, time_idx)
        
        # Save CSV files for Gephi
        nodes_path = self.output_dir / f"{export_name}_nodes.csv"
        edges_path = self.output_dir / f"{export_name}_edges.csv"
        
        nodes_data.to_csv(nodes_path, index=False)
        edges_data.to_csv(edges_path, index=False)
        
        # Create Gephi project file (.gephi)
        project_path = self._create_gephi_project(export_name, nodes_path, edges_path, network_system)
        
        print(f"✅ Exported to Gephi:")
        print(f"   Nodes: {nodes_path}")
        print(f"   Edges: {edges_path}")
        print(f"   Project: {project_path}")
        
        return {
            'nodes': str(nodes_path),
            'edges': str(edges_path),
            'project': str(project_path)
        }
    
    def export_temporal_network(self, network_system, trajectory: np.ndarray,
                              t: np.ndarray, frame_skip: int = 5,
                              export_name: str = "temporal_network") -> str:
        """
        Export temporal network for dynamic analysis in Gephi.
        
        Args:
            network_system: NetworkSystem object
            trajectory: Network trajectory
            t: Time array
            frame_skip: Skip frames for efficiency
            export_name: Base name for export
            
        Returns:
            Path to temporal edges file
        """
        print(f"🕐 Exporting temporal network...")
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
        
        # Create temporal edges file
        temporal_edges = []
        
        for time_idx in range(0, len(t), frame_skip):
            current_time = t[time_idx]
            current_state = traj_matrix[time_idx, :, :]
            
            # Compute dynamic edge weights based on synchronization
            for edge in network_system.topology.edges():
                i, j = edge
                
                # Compute synchronization between nodes
                if node_dim >= 2:
                    phase_i = np.arctan2(current_state[i, 1], current_state[i, 0])
                    phase_j = np.arctan2(current_state[j, 1], current_state[j, 0])
                    phase_diff = abs(phase_i - phase_j)
                    phase_diff = min(phase_diff, 2*np.pi - phase_diff)
                    sync_strength = 1 - (phase_diff / np.pi)
                else:
                    # Correlation-based for 1D systems
                    window_size = min(20, time_idx + 1)
                    start_idx = max(0, time_idx - window_size + 1)
                    
                    if window_size > 5:
                        corr = np.corrcoef(
                            traj_matrix[start_idx:time_idx + 1, i, 0],
                            traj_matrix[start_idx:time_idx + 1, j, 0]
                        )[0, 1]
                        sync_strength = corr if not np.isnan(corr) else 0
                    else:
                        sync_strength = 0
                
                # Add temporal edge
                temporal_edges.append({
                    'Source': i,
                    'Target': j,
                    'Weight': sync_strength,
                    'Time': current_time,
                    'TimeIndex': time_idx,
                    'Type': 'Undirected'
                })
        
        # Save temporal edges
        temporal_df = pd.DataFrame(temporal_edges)
        temporal_path = self.output_dir / f"{export_name}_temporal_edges.csv"
        temporal_df.to_csv(temporal_path, index=False)
        
        # Create nodes file with temporal attributes
        nodes_temporal = []
        for time_idx in range(0, len(t), frame_skip):
            current_time = t[time_idx]
            current_state = traj_matrix[time_idx, :, :]
            
            for i in range(num_nodes):
                node_data = {
                    'Id': i,
                    'Label': f'Node {i}',
                    'Time': current_time,
                    'TimeIndex': time_idx
                }
                
                # Add state variables
                for var_idx in range(node_dim):
                    node_data[f'Variable_{var_idx}'] = current_state[i, var_idx]
                
                # Add derived properties
                if node_dim >= 2:
                    phase = np.arctan2(current_state[i, 1], current_state[i, 0])
                    magnitude = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
                    node_data['Phase'] = phase
                    node_data['Magnitude'] = magnitude
                
                # Network properties
                node_data['Degree'] = network_system.topology.degree(i)
                node_data['ClusteringCoefficient'] = nx.clustering(network_system.topology, i)
                
                nodes_temporal.append(node_data)
        
        nodes_temporal_df = pd.DataFrame(nodes_temporal)
        nodes_temporal_path = self.output_dir / f"{export_name}_temporal_nodes.csv"
        nodes_temporal_df.to_csv(nodes_temporal_path, index=False)
        
        print(f"✅ Exported temporal network:")
        print(f"   Temporal edges: {temporal_path}")
        print(f"   Temporal nodes: {nodes_temporal_path}")
        
        return str(temporal_path)
    
    def export_stimulation_analysis(self, network_system, 
                                  trajectory_control: np.ndarray,
                                  trajectory_stimulated: np.ndarray,
                                  t: np.ndarray, stimulation_protocol,
                                  export_name: str = "stimulation_analysis") -> Dict[str, str]:
        """
        Export stimulation analysis data for Gephi.
        
        Creates comparative datasets showing network changes due to stimulation.
        
        Args:
            network_system: NetworkSystem object
            trajectory_control: Control trajectory
            trajectory_stimulated: Stimulated trajectory
            t: Time array
            stimulation_protocol: Stimulation protocol used
            export_name: Base name for exports
            
        Returns:
            Dictionary with paths to exported files
        """
        print(f"⚡ Exporting stimulation analysis...")
        
        # Export both conditions
        control_files = self.export_static_network(
            network_system, trajectory_control, t, -1, f"{export_name}_control"
        )
        
        stimulated_files = self.export_static_network(
            network_system, trajectory_stimulated, t, -1, f"{export_name}_stimulated"
        )
        
        # Create difference analysis
        difference_data = self._compute_stimulation_differences(
            network_system, trajectory_control, trajectory_stimulated, t, stimulation_protocol
        )
        
        # Save difference data
        diff_path = self.output_dir / f"{export_name}_differences.csv"
        difference_data.to_csv(diff_path, index=False)
        
        # Create analysis summary
        summary_path = self._create_analysis_summary(
            network_system, stimulation_protocol, export_name,
            control_files, stimulated_files, str(diff_path)
        )
        
        print(f"✅ Exported stimulation analysis complete")
        
        return {
            'control_nodes': control_files['nodes'],
            'control_edges': control_files['edges'],
            'stimulated_nodes': stimulated_files['nodes'],
            'stimulated_edges': stimulated_files['edges'],
            'differences': str(diff_path),
            'summary': str(summary_path)
        }
    
    def _prepare_nodes_data(self, network_system, trajectory: Optional[np.ndarray],
                           t: Optional[np.ndarray], time_idx: int) -> pd.DataFrame:
        """Prepare nodes data for Gephi export."""
        
        nodes_data = []
        num_nodes = network_system.num_nodes
        
        for i in range(num_nodes):
            node_info = {
                'Id': i,
                'Label': f'Node {i}',
                'Degree': network_system.topology.degree(i),
                'ClusteringCoefficient': nx.clustering(network_system.topology, i)
            }
            
            # Add centrality measures
            try:
                betweenness = nx.betweenness_centrality(network_system.topology)
                closeness = nx.closeness_centrality(network_system.topology)
                eigenvector = nx.eigenvector_centrality(network_system.topology, max_iter=1000)
                
                node_info['BetweennessCentrality'] = betweenness[i]
                node_info['ClosenessCentrality'] = closeness[i]
                node_info['EigenvectorCentrality'] = eigenvector[i]
            except:
                # Fallback if centrality computation fails
                node_info['BetweennessCentrality'] = 0
                node_info['ClosenessCentrality'] = 0
                node_info['EigenvectorCentrality'] = 0
            
            # Add dynamic properties if trajectory provided
            if trajectory is not None and t is not None:
                node_dim = network_system.node_dim
                traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
                current_state = traj_matrix[time_idx, :, :]
                
                # State variables
                for var_idx in range(node_dim):
                    node_info[f'Variable_{var_idx}'] = current_state[i, var_idx]
                
                # Derived properties
                if node_dim >= 2:
                    phase = np.arctan2(current_state[i, 1], current_state[i, 0])
                    magnitude = np.sqrt(current_state[i, 0]**2 + current_state[i, 1]**2)
                    node_info['Phase'] = phase
                    node_info['Magnitude'] = magnitude
                    
                    # Node size and color for Gephi
                    node_info['Size'] = 10 + 20 * (magnitude / np.max([
                        np.sqrt(s[0]**2 + s[1]**2) for s in current_state
                    ]))
                    node_info['Color'] = f"rgb({int(255 * (phase + np.pi) / (2 * np.pi))}, {int(255 * magnitude)}, 150)"
                
                # Time information
                node_info['Time'] = t[time_idx] if t is not None else 0
            
            nodes_data.append(node_info)
        
        return pd.DataFrame(nodes_data)
    
    def _prepare_edges_data(self, network_system, trajectory: Optional[np.ndarray],
                           t: Optional[np.ndarray], time_idx: int) -> pd.DataFrame:
        """Prepare edges data for Gephi export."""
        
        edges_data = []
        
        for edge in network_system.topology.edges():
            i, j = edge
            
            edge_info = {
                'Source': i,
                'Target': j,
                'Type': 'Undirected',
                'Weight': network_system.coupling_strength,
                'Id': f"{i}-{j}"
            }
            
            # Add dynamic edge properties
            if trajectory is not None and t is not None:
                num_nodes = network_system.num_nodes
                node_dim = network_system.node_dim
                traj_matrix = trajectory.reshape(len(t), num_nodes, node_dim)
                
                # Compute synchronization
                if node_dim >= 2:
                    current_state = traj_matrix[time_idx, :, :]
                    phase_i = np.arctan2(current_state[i, 1], current_state[i, 0])
                    phase_j = np.arctan2(current_state[j, 1], current_state[j, 0])
                    
                    phase_diff = abs(phase_i - phase_j)
                    phase_diff = min(phase_diff, 2*np.pi - phase_diff)
                    sync_strength = 1 - (phase_diff / np.pi)
                    
                    edge_info['Synchronization'] = sync_strength
                    edge_info['Weight'] = sync_strength * network_system.coupling_strength
                
                # Time-averaged correlation
                window_size = min(50, len(t))
                start_idx = max(0, time_idx - window_size + 1)
                end_idx = time_idx + 1
                
                if end_idx - start_idx > 5:
                    corr = np.corrcoef(
                        traj_matrix[start_idx:end_idx, i, 0],
                        traj_matrix[start_idx:end_idx, j, 0]
                    )[0, 1]
                    edge_info['Correlation'] = corr if not np.isnan(corr) else 0
                else:
                    edge_info['Correlation'] = 0
            
            edges_data.append(edge_info)
        
        return pd.DataFrame(edges_data)
    
    def _create_gephi_project(self, export_name: str, nodes_path: Path, 
                             edges_path: Path, network_system) -> str:
        """Create Gephi project configuration file."""
        
        project_config = {
            "project_name": f"NetworkDynamics_{export_name}",
            "description": f"NetworkDynamics export: {network_system.name}",
            "network_info": {
                "num_nodes": network_system.num_nodes,
                "num_edges": network_system.topology.number_of_edges(),
                "coupling_strength": network_system.coupling_strength,
                "topology_type": type(network_system.topology).__name__
            },
            "files": {
                "nodes": str(nodes_path.name),
                "edges": str(edges_path.name)
            },
            "import_instructions": {
                "step_1": "Open Gephi and create new project",
                "step_2": f"Import nodes from: {nodes_path.name}",
                "step_3": f"Import edges from: {edges_path.name}",
                "step_4": "Apply Force Atlas 2 layout for best visualization",
                "step_5": "Color nodes by 'Magnitude' or 'Phase' attribute",
                "step_6": "Size nodes by 'Size' attribute",
                "step_7": "Color edges by 'Synchronization' or 'Weight'"
            },
            "recommended_settings": {
                "layout": "Force Atlas 2",
                "node_color": "Magnitude or Phase",
                "node_size": "Size or Degree", 
                "edge_color": "Synchronization",
                "edge_thickness": "Weight"
            }
        }
        
        project_path = self.output_dir / f"{export_name}_gephi_config.json"
        with open(project_path, 'w') as f:
            json.dump(project_config, f, indent=2)
        
        return str(project_path)
    
    def _compute_stimulation_differences(self, network_system,
                                       trajectory_control: np.ndarray,
                                       trajectory_stimulated: np.ndarray,
                                       t: np.ndarray, stimulation_protocol) -> pd.DataFrame:
        """Compute differences between control and stimulated conditions."""
        
        num_nodes = network_system.num_nodes
        node_dim = network_system.node_dim
        
        traj_ctrl = trajectory_control.reshape(len(t), num_nodes, node_dim)
        traj_stim = trajectory_stimulated.reshape(len(t), num_nodes, node_dim)
        
        differences = []
        
        for i in range(num_nodes):
            # Compute node-level differences
            diff_data = {
                'NodeId': i,
                'IsStimulationTarget': i in stimulation_protocol.target_nodes,
                'Degree': network_system.topology.degree(i)
            }
            
            # Activity differences
            for var_idx in range(node_dim):
                ctrl_var = traj_ctrl[:, i, var_idx]
                stim_var = traj_stim[:, i, var_idx]
                
                diff_data[f'MeanDiff_Var{var_idx}'] = np.mean(stim_var - ctrl_var)
                diff_data[f'StdDiff_Var{var_idx}'] = np.std(stim_var - ctrl_var)
                diff_data[f'MaxDiff_Var{var_idx}'] = np.max(np.abs(stim_var - ctrl_var))
            
            # Phase differences (if applicable)
            if node_dim >= 2:
                ctrl_phases = np.arctan2(traj_ctrl[:, i, 1], traj_ctrl[:, i, 0])
                stim_phases = np.arctan2(traj_stim[:, i, 1], traj_stim[:, i, 0])
                
                # Circular difference
                phase_diffs = np.angle(np.exp(1j * (stim_phases - ctrl_phases)))
                diff_data['MeanPhaseDiff'] = np.mean(phase_diffs)
                diff_data['StdPhaseDiff'] = np.std(phase_diffs)
            
            differences.append(diff_data)
        
        return pd.DataFrame(differences)
    
    def _create_analysis_summary(self, network_system, stimulation_protocol,
                               export_name: str, control_files: Dict, 
                               stimulated_files: Dict, diff_path: str) -> str:
        """Create comprehensive analysis summary for Gephi."""
        
        summary_content = f"""
# NetworkDynamics - Gephi Analysis Guide

## Project: {export_name}

### Network Information
- **Name**: {network_system.name}
- **Nodes**: {network_system.num_nodes}
- **Edges**: {network_system.topology.number_of_edges()}
- **Topology**: {type(network_system.topology).__name__}
- **Coupling Strength**: {network_system.coupling_strength}

### Stimulation Protocol
- **Type**: {stimulation_protocol.__class__.__name__}
- **Target Nodes**: {stimulation_protocol.target_nodes}
- **Amplitude**: {stimulation_protocol.amplitude}
- **Start Time**: {stimulation_protocol.start_time}s
- **Duration**: {stimulation_protocol.duration}s

### Files Exported
- **Control Nodes**: {control_files['nodes']}
- **Control Edges**: {control_files['edges']}
- **Stimulated Nodes**: {stimulated_files['nodes']}
- **Stimulated Edges**: {stimulated_files['edges']}
- **Differences**: {diff_path}

### Gephi Import Instructions

1. **Open Gephi** and create a new project
2. **Import Control Network**:
   - Data Laboratory → Import Spreadsheet → Import {control_files['nodes']}
   - Choose "Nodes table" and import
   - Import Spreadsheet → Import {control_files['edges']} 
   - Choose "Edges table" and import

3. **Recommended Layout**: Force Atlas 2
   - Go to Layout panel
   - Select "Force Atlas 2"
   - Adjust settings: Scaling: 2.0, Gravity: 1.0
   - Run until network stabilizes

4. **Node Styling**:
   - **Size**: Ranking → Choose "Degree" or "Magnitude"
   - **Color**: Partition → Choose "Phase" or continuous ranking with "Magnitude"

5. **Edge Styling**:
   - **Thickness**: Ranking → Choose "Weight" or "Synchronization"
   - **Color**: Ranking → Choose "Synchronization" (high = warm colors)

6. **Analysis**:
   - Statistics panel → Run modularity detection
   - Statistics panel → Compute network diameter
   - Filter nodes by stimulation target status

### Advanced Analysis
- Compare control vs stimulated networks by importing both
- Use difference data to identify most affected nodes
- Apply community detection to find network modules
- Analyze path lengths and centrality changes

### Publication Tips
- Use Preview panel for high-quality exports
- Export as SVG for papers, PNG for presentations
- Apply smooth edges and labels for clarity
- Use consistent color schemes across figures

---
Generated by NetworkDynamics framework
        """
        
        summary_path = self.output_dir / f"{export_name}_analysis_guide.md"
        with open(summary_path, 'w') as f:
            f.write(summary_content)
        
        return str(summary_path)


def export_for_gephi(network_system, trajectory: np.ndarray, t: np.ndarray,
                    export_name: str = "network_analysis",
                    export_dir: str = "gephi_exports") -> Dict[str, str]:
    """
    Quick export function for Gephi analysis.
    
    Args:
        network_system: NetworkSystem object
        trajectory: Network trajectory
        t: Time array
        export_name: Name for export files
        export_dir: Directory for exports
        
    Returns:
        Dictionary with exported file paths
    """
    exporter = GephiExporter(export_dir)
    return exporter.export_static_network(network_system, trajectory, t, -1, export_name)


def create_gephi_tutorial(save_path: str = "gephi_tutorial.md") -> str:
    """
    Create comprehensive tutorial for using NetworkDynamics data with Gephi.
    
    Args:
        save_path: Path to save tutorial
        
    Returns:
        Path to saved tutorial
    """
    tutorial_content = """
# 🎨 NetworkDynamics → Gephi: Professional Network Visualization Guide

## Why Gephi?
Gephi is the industry standard for network analysis and visualization, used by researchers worldwide for creating stunning, publication-quality network visualizations.

## 🚀 Quick Start: 5 Minutes to Beautiful Networks

### Step 1: Export from NetworkDynamics
```python
# In your NetworkDynamics script
from visualization.gephi_export import export_for_gephi

# After running your simulation
files = export_for_gephi(network, trajectory, t, "my_seizure_network")
```

### Step 2: Import to Gephi
1. **Download Gephi** (free): https://gephi.org/
2. **Open Gephi** → New Project
3. **Import Nodes**: Data Laboratory → Import Spreadsheet → Select your `*_nodes.csv`
4. **Import Edges**: Data Laboratory → Import Spreadsheet → Select your `*_edges.csv`

### Step 3: Create Stunning Visualization
1. **Layout**: Overview → Layout → Force Atlas 2 → Run
2. **Node Size**: Appearance → Nodes → Size → Ranking → Choose "Degree" or "Magnitude"
3. **Node Color**: Appearance → Nodes → Color → Ranking → Choose "Phase" or "Centrality"
4. **Edge Thickness**: Appearance → Edges → Size → Ranking → Choose "Weight"

## 🎯 Advanced Techniques for Seizure Research

### Network Community Detection
```
Statistics → Modularity → Run
Appearance → Nodes → Color → Partition → Modularity Class
```
**Result**: Identify network modules that synchronize together during seizures

### Centrality Analysis
```
Statistics → Network Diameter → Run (computes all centralities)
Appearance → Nodes → Size → Ranking → Betweenness Centrality
```
**Result**: Find the most important nodes in seizure propagation

### Temporal Analysis
```
Import temporal_edges.csv with time information
Use Timeline at bottom to scrub through time
Watch synchronization patterns evolve
```

### Publication-Quality Export
```
Preview → Configure:
- Show Node Labels: Yes
- Edge Thickness: 0.1 - 5.0
- Label Size: Adjust for readability
Export → SVG (for papers) or PNG (for presentations)
```

## 🎬 Creating Stunning Seizure Visualizations

### Color Schemes for Seizure Research
- **Healthy State**: Cool colors (blues, greens)
- **Seizure Activity**: Warm colors (reds, oranges)
- **Synchronization**: Color gradient from blue (low) to red (high)

### Layout Strategies
- **Force Atlas 2**: Best for most networks
- **Circular**: Good for ring networks
- **Hierarchical**: Good for tree-like structures
- **Geographic**: If you have spatial coordinates

### Animation Techniques
1. **Export multiple time points** from NetworkDynamics
2. **Import each as separate workspace** in Gephi
3. **Use consistent layout** across all time points
4. **Export each frame** as PNG
5. **Combine frames** into video using external tools

## 📊 Seizure-Specific Analysis Workflows

### Workflow 1: Seizure Onset Analysis
```python
# Export pre-ictal and ictal states
pre_ictal_files = export_for_gephi(network, trajectory, t, "pre_ictal", time_idx=onset_idx-10)
ictal_files = export_for_gephi(network, trajectory, t, "ictal", time_idx=onset_idx+10)
```

**In Gephi**: Compare network structure and identify onset patterns

### Workflow 2: Stimulation Response
```python
# Export control and stimulated conditions
control_files = export_for_gephi(network, control_trajectory, t, "control")
stim_files = export_for_gephi(network, stimulated_trajectory, t, "stimulated") 
```

**In Gephi**: Analyze how stimulation changes network connectivity

### Workflow 3: Network Propagation
```python
# Export temporal network
exporter.export_temporal_network(network, trajectory, t, "propagation")
```

**In Gephi**: Use timeline to watch seizure spread through network

## 🏆 Pro Tips for Seizure Research

1. **Consistent Styling**: Use same colors/sizes across all figures
2. **Clear Labels**: Make node labels readable in final export
3. **Highlight Targets**: Use special styling for stimulation targets
4. **Show Hierarchy**: Use layout to emphasize important nodes
5. **Animate Carefully**: Don't make changes too fast - let viewers absorb

## 🎓 Learning Resources
- **Gephi Tutorials**: https://gephi.org/tutorials/
- **Network Analysis**: Newman, M. "Networks: An Introduction"
- **Seizure Networks**: Kramer & Cash "Epilepsy as a Disorder of Cortical Network Organization"

---
**Transform your NetworkDynamics simulations into publication-ready network visualizations with Gephi!**
    """
    
    with open(save_path, 'w') as f:
        f.write(tutorial_content)
    
    print(f"✅ Created Gephi tutorial: {save_path}")
    return save_path