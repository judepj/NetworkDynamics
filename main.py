#!/usr/bin/env python3
"""
NetworkDynamics CLI: Network-based seizure dynamics modeling and analysis

This module provides the main entry point for running network dynamics experiments
comparing different models on coupled oscillator networks with stimulation protocols.

Usage examples:

=== FOR SPYDER IDE USERS ===
Use runfile() function to execute with arguments:

# Basic network experiments
runfile('main.py', args='--network kuramoto_ring --nodes 10 --coupling 0.5')
runfile('main.py', args='--network wilson_cowan --nodes 6 --coupling 0.2 --topology small_world')
runfile('main.py', args='--network epileptor --nodes 4 --coupling 0.1 --topology scale_free')

# With stimulation
runfile('main.py', args='--network kuramoto_ring --nodes 8 --stimulation pulse --stim_time 5.0 --stim_amplitude 2.0')
runfile('main.py', args='--network wilson_cowan --stimulation square_wave --stim_freq 10 --stim_duration 2.0')

# Advanced configurations
runfile('main.py', args='--network epileptor --config experiments/experiment_configs/seizure_network.json')

# List available networks and stimulations
runfile('main.py', args='--list-networks')
runfile('main.py', args='--list-stimulations')

=== FOR TERMINAL/COMMAND LINE USERS ===
Use python main.py with arguments:

# Basic network experiments  
python main.py --network kuramoto_ring --nodes 10 --coupling 0.5
python main.py --network wilson_cowan --nodes 6 --coupling 0.2 --topology small_world
python main.py --network epileptor --nodes 4 --coupling 0.1 --topology scale_free

# With stimulation
python main.py --network kuramoto_ring --nodes 8 --stimulation pulse --stim_time 5.0 --stim_amplitude 2.0
python main.py --network wilson_cowan --stimulation square_wave --stim_freq 10 --stim_duration 2.0

# Advanced configurations
python main.py --network epileptor --config experiments/experiment_configs/seizure_network.json

# List available networks and stimulations  
python main.py --list-networks
python main.py --list-stimulations
"""

import os
import argparse
import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='NetworkDynamics: Network-based seizure dynamics modeling',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Network selection
    parser.add_argument('--network', type=str, default='kuramoto_ring',
                        help='Network type (kuramoto_ring, wilson_cowan, epileptor)')
    
    parser.add_argument('--list-networks', action='store_true',
                        help='List all available network types')
    
    parser.add_argument('--list-stimulations', action='store_true', 
                        help='List all available stimulation protocols')
    
    # Network parameters
    parser.add_argument('--nodes', type=int, default=10,
                        help='Number of nodes in network')
    
    parser.add_argument('--coupling', type=float, default=0.5,
                        help='Coupling strength between nodes')
    
    parser.add_argument('--topology', type=str, default='ring',
                        help='Network topology (ring, small_world, scale_free, complete)')
    
    # Stimulation parameters
    parser.add_argument('--stimulation', type=str, default='none',
                        help='Stimulation protocol (none, pulse, square_wave, sinusoidal)')
    
    parser.add_argument('--stim_nodes', type=str, default='0',
                        help='Target nodes for stimulation (comma-separated)')
    
    parser.add_argument('--stim_amplitude', type=float, default=1.0,
                        help='Stimulation amplitude')
    
    parser.add_argument('--stim_time', type=float, default=5.0,
                        help='Stimulation start time')
    
    parser.add_argument('--stim_duration', type=float, default=1.0,
                        help='Stimulation duration')
    
    parser.add_argument('--stim_freq', type=float, default=10.0,
                        help='Stimulation frequency (Hz)')
    
    # Simulation parameters
    parser.add_argument('--t_span', type=float, default=20.0,
                        help='Simulation time span')
    
    parser.add_argument('--dt', type=float, default=0.01,
                        help='Time step for simulation')
    
    parser.add_argument('--noise', type=float, default=0.01,
                        help='Noise level')
    
    # Experiment parameters
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON configuration file')
    
    parser.add_argument('--output', type=str, default='results',
                        help='Directory to save results')
    
    return parser.parse_args()


def list_available_networks():
    """List all available network types."""
    networks = {
        'kuramoto_ring': 'Kuramoto oscillators in ring topology',
        'kuramoto_small_world': 'Kuramoto oscillators in small-world topology', 
        'kuramoto_complete': 'Kuramoto oscillators in all-to-all topology',
        'wilson_cowan': 'Wilson-Cowan neural populations',
        'wilson_cowan_seizure': 'Wilson-Cowan network for seizure dynamics',
        'epileptor': 'Epileptor populations for seizure modeling',
        'epileptor_seizure': 'Epileptor network for seizure onset',
        'stuart_landau': 'Stuart-Landau amplitude-phase oscillators',
        'stuart_landau_seizure': 'Stuart-Landau network for seizure onset dynamics',
        'stuart_landau_amplitude_death': 'Stuart-Landau network with amplitude death',
        'stuart_landau_chimera': 'Stuart-Landau network for chimera states'
    }
    
    print("\nAvailable Network Systems:")
    print("=" * 50)
    for name, description in networks.items():
        print(f"  {name:<25} - {description}")
    print()


def list_available_stimulations():
    """List all available stimulation protocols."""
    stimulations = {
        'none': 'No stimulation (control condition)',
        'pulse': 'Single pulse stimulation',
        'square_wave': 'Square wave stimulation', 
        'sinusoidal': 'Sinusoidal stimulation'
    }
    
    print("\nAvailable Stimulation Protocols:")
    print("=" * 50)
    for name, description in stimulations.items():
        print(f"  {name:<15} - {description}")
    print()


def main():
    """Main entry point."""
    args = parse_args()
    
    # List networks if requested
    if args.list_networks:
        list_available_networks()
        return
    
    # List stimulations if requested  
    if args.list_stimulations:
        list_available_stimulations()
        return
    
    print(f"NetworkDynamics: {args.network} network with {args.nodes} nodes")
    
    # Import experiment runner
    try:
        from experiments.run_network_experiment import run_network_experiment, get_default_config
        
        # Create configuration from arguments
        config = get_default_config(args.network)
        
        # Override with command line arguments
        config['network']['num_nodes'] = args.nodes
        config['network']['coupling_strength'] = args.coupling
        config['network']['topology'] = args.topology
        
        config['simulation']['t_span'] = [0, args.t_span]
        config['simulation']['dt'] = args.dt
        config['simulation']['noise_level'] = args.noise
        
        # Configure stimulation
        if args.stimulation != 'none':
            target_nodes = [int(x.strip()) for x in args.stim_nodes.split(',')]
            config['stimulation'] = {
                'type': args.stimulation,
                'target_nodes': target_nodes,
                'amplitude': args.stim_amplitude,
                'pulse_time': args.stim_time,
                'pulse_width': args.stim_duration,
                'frequency': args.stim_freq,
                'start_time': args.stim_time,
                'duration': args.stim_duration
            }
        
        # Override with config file if provided
        if args.config and os.path.exists(args.config):
            with open(args.config, 'r') as f:
                file_config = json.load(f)
            
            # Merge configurations
            for section, values in file_config.items():
                if section in config:
                    config[section].update(values)
                else:
                    config[section] = values
            
            print(f"📋 Loaded configuration from {args.config}")
        
        print(f"\\n🚀 Running experiment...")
        
        # Run the actual experiment
        results = run_network_experiment(args.network, config, args.output)
        
        # Print comprehensive summary
        print(f"\\n" + "="*60)
        print("🎉 EXPERIMENT COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        network_info = results['network_info']
        print(f"\\n🧠 Network Analysis:")
        print(f"   Name: {network_info['name']}")
        print(f"   Nodes: {network_info['num_nodes']}")
        print(f"   Edges: {network_info['num_edges']}")
        print(f"   Dimension: {network_info['total_dimension']}D")
        
        control_metrics = results['control_metrics']
        print(f"\\n📊 Control Condition:")
        print(f"   Final Synchronization: {control_metrics['final_synchronization']:.3f}")
        print(f"   Mean Correlation: {control_metrics['mean_correlation']:.3f}")
        print(f"   Network Coherence: {control_metrics['network_coherence']:.3f}")
        
        if 'stimulated_metrics' in results:
            stim_metrics = results['stimulated_metrics']
            effect = results['stimulation_effect']
            
            print(f"\\n⚡ Stimulation Condition:")
            print(f"   Final Synchronization: {stim_metrics['final_synchronization']:.3f}")
            print(f"   Stimulation Effect: {effect['sync_difference']:+.4f}")
            
            stim_info = results['stimulation_info']
            print(f"\\n🎯 Stimulation Protocol:")
            print(f"   Type: {stim_info['type']}")
            print(f"   Targets: {stim_info['target_nodes']}")
            print(f"   Amplitude: {stim_info['amplitude']}")
        
        viz_files = results.get('visualization_files', {})
        if viz_files:
            print(f"\\n🎨 Visualizations Created:")
            for viz_type, file_path in viz_files.items():
                if isinstance(file_path, dict):
                    print(f"   {viz_type}: {len(file_path)} files")
                else:
                    print(f"   {viz_type}: {file_path}")
        
        print(f"\\n📁 Results saved in: {args.output}/{args.network}/")
        print(f"⏱️  Experiment duration: {results['experiment_duration']:.2f} seconds")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Experiment failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback to simple mode
        print(f"\\n🚧 Falling back to simple mode:")
        print(f"  Network: {args.network} ({args.nodes} nodes, {args.coupling} coupling)")
        print(f"  Topology: {args.topology}")
        print(f"  Stimulation: {args.stimulation}")
        print(f"  Simulation: {args.t_span}s with dt={args.dt}")
        print(f"\\n💡 Run with simpler parameters or check configuration file")


if __name__ == "__main__":
    main()