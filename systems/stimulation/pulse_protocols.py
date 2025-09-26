"""
Pulse-based stimulation protocols.

This module implements various pulse-based stimulation patterns commonly used
in seizure intervention and network dynamics studies.
"""

import numpy as np
from typing import List, Optional, Union
from .stimulation_base import BaseStimulation


class PulseStimulation(BaseStimulation):
    """
    Single pulse stimulation protocol.
    
    Delivers a brief pulse stimulus at a specified time with configurable
    amplitude and width.
    """
    
    def __init__(self,
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 pulse_time: float = 5.0,
                 pulse_width: float = 0.1,
                 target_variable: int = 0):
        """
        Initialize single pulse stimulation.
        
        Args:
            target_nodes: Node(s) to stimulate
            amplitude: Pulse amplitude
            pulse_time: Time when pulse occurs
            pulse_width: Duration of pulse
            target_variable: Which state variable to stimulate
        """
        super().__init__(
            target_nodes=target_nodes,
            amplitude=amplitude,
            start_time=pulse_time,
            duration=pulse_width,
            target_variable=target_variable
        )
        self.pulse_time = pulse_time
        self.pulse_width = pulse_width
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute pulse stimulation input.
        
        Returns constant amplitude during pulse window, zero otherwise.
        """
        if self.pulse_time <= t <= (self.pulse_time + self.pulse_width):
            return self.create_stimulation_vector(node_state, self.amplitude)
        else:
            return np.zeros_like(node_state)


class SquareWaveStimulation(BaseStimulation):
    """
    Square wave stimulation protocol.
    
    Delivers periodic square wave pulses with configurable frequency,
    duty cycle, and amplitude.
    """
    
    def __init__(self,
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 frequency: float = 10.0,
                 duty_cycle: float = 0.5,
                 start_time: float = 0.0,
                 duration: Optional[float] = None,
                 target_variable: int = 0):
        """
        Initialize square wave stimulation.
        
        Args:
            target_nodes: Node(s) to stimulate
            amplitude: Peak amplitude
            frequency: Stimulation frequency (Hz)
            duty_cycle: Fraction of period when stimulus is "on" (0-1)
            start_time: When to start stimulation
            duration: Total duration of stimulation
            target_variable: Which state variable to stimulate
        """
        super().__init__(
            target_nodes=target_nodes,
            amplitude=amplitude,
            start_time=start_time,
            duration=duration,
            target_variable=target_variable
        )
        self.frequency = frequency
        self.duty_cycle = duty_cycle
        self.period = 1.0 / frequency
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute square wave stimulation input.
        
        Returns amplitude during "on" phase, zero during "off" phase.
        """
        # Time relative to stimulation start
        relative_time = t - self.start_time
        
        # Phase within current period
        phase = (relative_time % self.period) / self.period
        
        if phase < self.duty_cycle:
            return self.create_stimulation_vector(node_state, self.amplitude)
        else:
            return np.zeros_like(node_state)


class SinusoidalStimulation(BaseStimulation):
    """
    Sinusoidal stimulation protocol.
    
    Delivers smooth sinusoidal stimulation with configurable frequency and amplitude.
    """
    
    def __init__(self,
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 frequency: float = 10.0,
                 phase: float = 0.0,
                 start_time: float = 0.0,
                 duration: Optional[float] = None,
                 target_variable: int = 0):
        """
        Initialize sinusoidal stimulation.
        
        Args:
            target_nodes: Node(s) to stimulate
            amplitude: Peak amplitude
            frequency: Stimulation frequency (Hz)
            phase: Phase offset (radians)
            start_time: When to start stimulation
            duration: Total duration of stimulation
            target_variable: Which state variable to stimulate
        """
        super().__init__(
            target_nodes=target_nodes,
            amplitude=amplitude,
            start_time=start_time,
            duration=duration,
            target_variable=target_variable
        )
        self.frequency = frequency
        self.phase = phase
        self.omega = 2 * np.pi * frequency
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute sinusoidal stimulation input.
        
        Returns sinusoidal waveform: amplitude * sin(ωt + φ)
        """
        relative_time = t - self.start_time
        stimulation_value = self.amplitude * np.sin(self.omega * relative_time + self.phase)
        
        return self.create_stimulation_vector(node_state, stimulation_value)


class ChirpStimulation(BaseStimulation):
    """
    Chirp (frequency sweep) stimulation protocol.
    
    Delivers stimulation with linearly varying frequency over time.
    Useful for frequency response analysis.
    """
    
    def __init__(self,
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 freq_start: float = 1.0,
                 freq_end: float = 50.0,
                 start_time: float = 0.0,
                 duration: float = 10.0,
                 target_variable: int = 0):
        """
        Initialize chirp stimulation.
        
        Args:
            target_nodes: Node(s) to stimulate
            amplitude: Peak amplitude
            freq_start: Starting frequency (Hz)
            freq_end: Ending frequency (Hz)
            start_time: When to start stimulation
            duration: Duration of frequency sweep
            target_variable: Which state variable to stimulate
        """
        super().__init__(
            target_nodes=target_nodes,
            amplitude=amplitude,
            start_time=start_time,
            duration=duration,
            target_variable=target_variable
        )
        self.freq_start = freq_start
        self.freq_end = freq_end
        self.freq_rate = (freq_end - freq_start) / duration
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute chirp stimulation input.
        
        Frequency increases linearly from freq_start to freq_end over duration.
        """
        relative_time = t - self.start_time
        
        # Linear frequency sweep
        instantaneous_freq = self.freq_start + self.freq_rate * relative_time
        omega = 2 * np.pi * instantaneous_freq
        
        # Integrated phase for chirp
        phase = 2 * np.pi * (
            self.freq_start * relative_time + 
            0.5 * self.freq_rate * relative_time**2
        )
        
        stimulation_value = self.amplitude * np.sin(phase)
        
        return self.create_stimulation_vector(node_state, stimulation_value)


class TrainStimulation(BaseStimulation):
    """
    Train of pulses stimulation protocol.
    
    Delivers a train of pulses with configurable frequency and pulse characteristics.
    """
    
    def __init__(self,
                 target_nodes: Union[int, List[int]],
                 amplitude: float = 1.0,
                 frequency: float = 10.0,
                 pulse_width: float = 0.01,
                 num_pulses: Optional[int] = None,
                 start_time: float = 0.0,
                 target_variable: int = 0):
        """
        Initialize pulse train stimulation.
        
        Args:
            target_nodes: Node(s) to stimulate
            amplitude: Pulse amplitude
            frequency: Pulse frequency (Hz)
            pulse_width: Width of each pulse
            num_pulses: Number of pulses (None for continuous)
            start_time: When to start pulse train
            target_variable: Which state variable to stimulate
        """
        self.frequency = frequency
        self.pulse_width = pulse_width
        self.num_pulses = num_pulses
        self.period = 1.0 / frequency
        
        # Calculate duration
        if num_pulses is not None:
            duration = num_pulses * self.period
        else:
            duration = None
        
        super().__init__(
            target_nodes=target_nodes,
            amplitude=amplitude,
            start_time=start_time,
            duration=duration,
            target_variable=target_variable
        )
    
    def compute_stimulation(self, t: float, node_idx: int, node_state: np.ndarray) -> np.ndarray:
        """
        Compute pulse train stimulation input.
        
        Returns amplitude during pulse windows, zero between pulses.
        """
        relative_time = t - self.start_time
        
        # Check if we've exceeded the number of pulses
        if self.num_pulses is not None:
            pulse_number = int(relative_time / self.period)
            if pulse_number >= self.num_pulses:
                return np.zeros_like(node_state)
        
        # Phase within current period
        phase = (relative_time % self.period) / self.period
        pulse_phase = self.pulse_width / self.period
        
        if phase < pulse_phase:
            return self.create_stimulation_vector(node_state, self.amplitude)
        else:
            return np.zeros_like(node_state)


def create_stimulation_protocol(protocol_type: str, **kwargs):
    """
    Factory function for creating stimulation protocols.
    
    Args:
        protocol_type: Type of stimulation ('pulse', 'square_wave', 'sinusoidal', 'chirp', 'train')
        **kwargs: Protocol-specific parameters
        
    Returns:
        Configured stimulation protocol
    """
    if protocol_type == 'none':
        return NoStimulation()
    
    elif protocol_type == 'pulse':
        return PulseStimulation(**kwargs)
    
    elif protocol_type == 'square_wave':
        return SquareWaveStimulation(**kwargs)
    
    elif protocol_type == 'sinusoidal':
        return SinusoidalStimulation(**kwargs)
    
    elif protocol_type == 'chirp':
        return ChirpStimulation(**kwargs)
    
    elif protocol_type == 'train':
        return TrainStimulation(**kwargs)
    
    else:
        raise ValueError(f"Unknown stimulation protocol: {protocol_type}")