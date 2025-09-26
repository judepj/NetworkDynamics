"""
Base classes for stimulation protocols.

This module defines the interface and base functionality for all stimulation protocols
used in network dynamics experiments.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union


class StimulationProtocol(ABC):
    """
    Abstract base class for all stimulation protocols.
    
    This class defines the interface that all stimulation protocols must implement
    to be used with NetworkSystem objects.
    """
    
    def __init__(self, 
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 start_time: float = 0.0,
                 duration: Optional[float] = None):
        """
        Initialize stimulation protocol.
        
        Args:
            target_nodes: Node index or list of node indices to stimulate
            amplitude: Stimulation amplitude
            start_time: When to start stimulation
            duration: Duration of stimulation (None for infinite)
        """
        self.target_nodes = [target_nodes] if isinstance(target_nodes, int) else target_nodes
        self.amplitude = amplitude
        self.start_time = start_time
        self.duration = duration
        self.end_time = start_time + duration if duration is not None else float('inf')
    
    @abstractmethod
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute stimulation input for a specific node at time t.
        
        Args:
            t: Current time
            node_idx: Index of the node being stimulated
            node_state: Current state of the node
            
        Returns:
            Stimulation input vector (same dimension as node state)
        """
        pass
    
    def is_active(self, t: float) -> bool:
        """Check if stimulation is active at time t."""
        return self.start_time <= t <= self.end_time
    
    def affects_node(self, node_idx: int) -> bool:
        """Check if stimulation affects a specific node."""
        return node_idx in self.target_nodes
    
    def __call__(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute stimulation input (callable interface for NetworkSystem).
        
        Args:
            t: Current time
            node_idx: Node index
            node_state: Current node state
            
        Returns:
            Stimulation input vector
        """
        if self.is_active(t) and self.affects_node(node_idx):
            return self.compute_stimulation(t, node_idx, node_state)
        else:
            return np.zeros_like(node_state)
    
    def get_info(self) -> Dict[str, Any]:
        """Get stimulation protocol information."""
        return {
            'type': self.__class__.__name__,
            'target_nodes': self.target_nodes,
            'amplitude': self.amplitude,
            'start_time': self.start_time,
            'duration': self.duration,
            'end_time': self.end_time
        }


class BaseStimulation(StimulationProtocol):
    """
    Base implementation with common functionality for stimulation protocols.
    
    This class provides default implementations for common stimulation patterns
    and utility methods.
    """
    
    def __init__(self, target_nodes: Union[int, List[int]], 
                 amplitude: float = 1.0, start_time: float = 0.0,
                 duration: Optional[float] = None,
                 target_variable: int = 0):
        """
        Initialize base stimulation.
        
        Args:
            target_nodes: Nodes to stimulate
            amplitude: Stimulation amplitude  
            start_time: Start time
            duration: Duration
            target_variable: Which state variable to stimulate (default: first)
        """
        super().__init__(target_nodes, amplitude, start_time, duration)
        self.target_variable = target_variable
    
    def create_stimulation_vector(self, node_state: np.ndarray, 
                                stimulation_value: float) -> np.ndarray:
        """
        Create stimulation vector targeting specific state variable.
        
        Args:
            node_state: Current node state
            stimulation_value: Stimulation intensity
            
        Returns:
            Stimulation vector
        """
        stim_vector = np.zeros_like(node_state)
        stim_vector[self.target_variable] = stimulation_value
        return stim_vector


class NoStimulation(StimulationProtocol):
    """
    Null stimulation protocol (no stimulation applied).
    
    Useful as a default or for control conditions.
    """
    
    def __init__(self):
        super().__init__(target_nodes=[], amplitude=0.0)
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """Return zero stimulation."""
        return np.zeros_like(node_state)
    
    def is_active(self, t: float) -> bool:
        """No stimulation is never active."""
        return False
    
    def affects_node(self, node_idx: int) -> bool:
        """No stimulation affects no nodes."""
        return False


def create_multi_site_stimulation(stimulation_protocols: List[StimulationProtocol]) -> 'MultiSiteStimulation':
    """
    Create a multi-site stimulation protocol from multiple individual protocols.
    
    Args:
        stimulation_protocols: List of individual stimulation protocols
        
    Returns:
        Combined multi-site stimulation protocol
    """
    return MultiSiteStimulation(stimulation_protocols)


class MultiSiteStimulation(StimulationProtocol):
    """
    Multi-site stimulation protocol combining multiple stimulation sources.
    
    This allows for complex stimulation patterns affecting multiple nodes
    with different protocols.
    """
    
    def __init__(self, protocols: List[StimulationProtocol]):
        """
        Initialize multi-site stimulation.
        
        Args:
            protocols: List of individual stimulation protocols
        """
        self.protocols = protocols
        
        # Extract global parameters
        all_targets = []
        for protocol in protocols:
            all_targets.extend(protocol.target_nodes)
        
        super().__init__(
            target_nodes=list(set(all_targets)),
            amplitude=1.0,  # Not used for multi-site
            start_time=min(p.start_time for p in protocols),
            duration=None  # Determined by individual protocols
        )
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute combined stimulation from all active protocols.
        
        Args:
            t: Current time
            node_idx: Node index
            node_state: Node state
            
        Returns:
            Combined stimulation input
        """
        total_stimulation = np.zeros_like(node_state)
        
        for protocol in self.protocols:
            if protocol.is_active(t) and protocol.affects_node(node_idx):
                total_stimulation += protocol.compute_stimulation(t, node_idx, node_state)
        
        return total_stimulation