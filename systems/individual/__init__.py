"""
Individual Oscillator Models

This module contains implementations of individual oscillator dynamics
that can be used as nodes in network systems.
"""

from .kuramoto import KuramotoOscillator, kuramoto_dynamics, kuramoto_coupling
from .wilson_cowan import WilsonCowanUnit, wilson_cowan_dynamics, wilson_cowan_coupling
from .epileptor import EpileptorNode, epileptor_dynamics, epileptor_coupling
from .stuart_landau import StuartLandauOscillator, stuart_landau_dynamics, stuart_landau_coupling

__all__ = [
    'KuramotoOscillator',
    'kuramoto_dynamics', 
    'kuramoto_coupling',
    'WilsonCowanUnit',
    'wilson_cowan_dynamics',
    'wilson_cowan_coupling', 
    'EpileptorNode',
    'epileptor_dynamics',
    'epileptor_coupling',
    'StuartLandauOscillator',
    'stuart_landau_dynamics',
    'stuart_landau_coupling'
]