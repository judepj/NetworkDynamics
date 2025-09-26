"""
NetworkDynamics Systems Module

This module provides network-based dynamical systems for seizure modeling and analysis.
Components include individual oscillators, network topologies, and stimulation protocols.
"""

from .network_base import NetworkSystem, create_network_topology, compute_synchronization_metrics
from .individual.kuramoto import KuramotoOscillator
from .individual.wilson_cowan import WilsonCowanUnit  
from .individual.epileptor import EpileptorNode
from .individual.stuart_landau import StuartLandauOscillator
from .stimulation.pulse_protocols import PulseStimulation, SquareWaveStimulation

__all__ = [
    # Individual oscillators
    'KuramotoOscillator',
    'WilsonCowanUnit', 
    'EpileptorNode',
    'StuartLandauOscillator',
    
    # Network systems
    'NetworkSystem',
    'CoupledOscillatorNetwork',
    
    # Stimulation
    'StimulationProtocol',
    'PulseStimulation',
    'SquareWaveStimulation',
    
    # Utilities
    'create_network_topology',
    'add_network_noise',
    'compute_synchronization'
]