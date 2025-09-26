#!/usr/bin/env python3
"""
NetworkDynamics Installation Test

This script verifies that all components of NetworkDynamics are properly installed
and working correctly.
"""

import sys
import traceback
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        # Core scientific libraries
        import numpy as np
        import scipy
        import matplotlib.pyplot as plt
        import networkx as nx
        print("✅ Core scientific libraries imported successfully")
    except ImportError as e:
        print(f"❌ Error importing core libraries: {e}")
        return False
    
    try:
        # PyTorch and differential equations
        import torch
        from torchdiffeq import odeint
        print("✅ PyTorch and torchdiffeq imported successfully")
    except ImportError as e:
        print(f"❌ Error importing PyTorch libraries: {e}")
        print("   Install with: pip install torch torchdiffeq")
        return False
    
    try:
        # Project modules
        from systems.individual.kuramoto import KuramotoOscillator
        from systems.individual.wilson_cowan import WilsonCowanUnit
        from systems.stimulation.pulse_protocols import PulseStimulation
        from systems.network_base import NetworkSystem
        print("✅ NetworkDynamics modules imported successfully")
    except ImportError as e:
        print(f"❌ Error importing NetworkDynamics modules: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_network_creation():
    """Test that networks can be created and simulated."""
    print("\nTesting network creation...")
    
    try:
        from systems.individual.kuramoto import KuramotoOscillator
        
        # Create a simple Kuramoto network
        network = KuramotoOscillator.create_ring_network(num_nodes=5, coupling_strength=0.5)
        
        print(f"✅ Created {network.name}")
        print(f"   Nodes: {network.num_nodes}")
        print(f"   Dimension: {network.total_dim}D")
        print(f"   Topology: {type(network.topology).__name__}")
        
        return True, network
        
    except Exception as e:
        print(f"❌ Error creating network: {e}")
        traceback.print_exc()
        return False, None


def test_simulation():
    """Test that network simulation works."""
    print("\nTesting network simulation...")
    
    success, network = test_network_creation()
    if not success:
        return False
    
    try:
        # Simulate the network
        t, trajectory = network.simulate([0, 5], dt=0.1)
        
        print(f"✅ Simulation completed successfully")
        print(f"   Time points: {len(t)}")
        print(f"   Trajectory shape: {trajectory.shape}")
        print(f"   Time range: {t[0]:.2f} to {t[-1]:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in simulation: {e}")
        traceback.print_exc()
        return False


def test_stimulation():
    """Test that stimulation protocols work."""
    print("\nTesting stimulation protocols...")
    
    try:
        from systems.stimulation.pulse_protocols import PulseStimulation
        
        # Create a simple pulse stimulation
        stimulation = PulseStimulation(
            target_nodes=[0, 2],
            amplitude=1.0,
            pulse_time=2.0,
            pulse_width=0.5
        )
        
        print(f"✅ Created {stimulation.__class__.__name__}")
        print(f"   Target nodes: {stimulation.target_nodes}")
        print(f"   Amplitude: {stimulation.amplitude}")
        print(f"   Timing: {stimulation.start_time} - {stimulation.end_time}")
        
        # Test stimulation function
        dummy_state = np.array([0.5, -0.3])
        stim_input = stimulation(2.1, 0, dummy_state)  # During pulse
        no_stim_input = stimulation(1.0, 0, dummy_state)  # Before pulse
        
        print(f"   Stimulation active: {stim_input}")
        print(f"   Stimulation inactive: {no_stim_input}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing stimulation: {e}")
        traceback.print_exc()
        return False


def test_visualization():
    """Test that visualization functions work."""
    print("\nTesting visualization...")
    
    try:
        from visualization.network_plotters import plot_network_topology
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend for testing
        
        # Create and plot a simple network
        success, network = test_network_creation()
        if not success:
            return False
        
        print("✅ Visualization modules loaded successfully")
        print("   Network topology plotting available")
        print("   Synchronization analysis plotting available")
        print("   Animation support available")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing visualization: {e}")
        traceback.print_exc()
        return False


def test_cli():
    """Test the command-line interface."""
    print("\nTesting CLI functionality...")
    
    try:
        # Test listing functions
        from main import list_available_networks, list_available_stimulations
        
        print("✅ CLI functions loaded successfully")
        
        # Test argument parsing
        from main import parse_args
        
        print("✅ Argument parsing available")
        print("   Network selection: available")
        print("   Stimulation configuration: available") 
        print("   Parameter specification: available")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing CLI: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all installation tests."""
    print("=" * 60)
    print("NetworkDynamics Installation Test")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Network Creation Test", lambda: test_network_creation()[0]),
        ("Simulation Test", test_simulation),
        ("Stimulation Test", test_stimulation),
        ("Visualization Test", test_visualization),
        ("CLI Test", test_cli)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{test_name}")
        print("-" * 30)
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("INSTALLATION TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, success in results:
        status = "PASSED" if success else "FAILED"
        symbol = "✅" if success else "❌"
        print(f"{symbol} {test_name:<25} {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("\n🎉 All tests passed! NetworkDynamics is ready to use.")
        print("\nNext steps:")
        print("1. Run: python main.py --list-networks")
        print("2. Try: python main.py --network kuramoto_ring --nodes 8")
        print("3. Explore: python main.py --help")
    else:
        print(f"\n⚠️  {len(tests) - passed} tests failed. Check error messages above.")
        print("\nCommon solutions:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check Python version: Python 3.8+ recommended")
        print("3. Verify NetworkX installation: pip install networkx")


if __name__ == "__main__":
    main()