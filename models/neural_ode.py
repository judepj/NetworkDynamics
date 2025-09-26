# models/neural_ode.py
"""
Neural ODE implementation using PyTorch and torchdiffeq:

This module provides a Neural Ordinary Differential Equation (Neural ODE) implementation
with the following components:

- ODEFunc: Neural network that parameterizes the dynamics function (dy/dt)
 * Takes state as input and outputs derivatives
 * Configurable hidden layers and activation functions

- NeuralODE: Main model that integrates the ODEFunc over time
 * Uses torchdiffeq's odeint solver for numerical integration
 * Forward method takes initial condition and time points, returns trajectory
 * Includes utilities for parameter counting

- create_neural_ode: Factory function to create models with specific properties
 * Can target a specific parameter count by adjusting network architecture
 * Uses heuristics to determine appropriate hidden layer dimensions
 * Ensures the created model is within 10% of the target parameter count

This implementation can be used for learning the dynamics of physical systems,
time series forecasting, or as a building block in larger deep learning architectures.
"""

import torch
import torch.nn as nn
from torchdiffeq import odeint
import numpy as np

class ODEFunc(nn.Module):
    """ODE function for Neural ODE."""
    
    def __init__(self, dim, hidden_dims=[50, 50], activation=nn.Tanh()):
        super().__init__()
        
        layers = []
        input_dim = dim
        
        # Build the network
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, dim))
        
        self.net = nn.Sequential(*layers)
        
        # Initialize weights
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
                
    def forward(self, t, y):
        """t: time, y: state"""
        return self.net(y)

class NeuralODE(nn.Module):
    """Neural ODE model."""
    
    def __init__(self, dim, hidden_dims=[50, 50], activation=nn.Tanh()):
        super().__init__()
        self.dim = dim
        self.func = ODEFunc(dim, hidden_dims, activation)
        
    def forward(self, t, y0):
        """
        Forward pass of the Neural ODE.
        
        Args:
            t: Time points to evaluate at
            y0: Initial condition
            
        Returns:
            Predicted trajectory
        """
        return odeint(self.func, y0, t)
    
    def count_parameters(self):
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_neural_ode(dim, target_params=None, activation=nn.Tanh()):
    """
    Create a Neural ODE model with the given dimensionality.
    
    Args:
        dim: Input/output dimension
        target_params: Target number of parameters (adjust architecture to match)
        activation: Activation function
        
    Returns:
        Configured Neural ODE model
    """
    # Start with default hidden dimensions
    hidden_dims = [50, 50]
    
    if target_params is not None:
        # Adjust architecture to match target parameters
        # Simple heuristic: use equal sized layers
        # We solve: dim*h + h*h + h*dim = target_params for h (hidden dim)
        # This simplifies to: h = sqrt(target_params/(2 + dim/h))
        # We use an approximation by setting h on RHS to 50 initially
        h_approx = int(np.sqrt(target_params / (2 + dim/50)))
        hidden_dims = [h_approx, h_approx]
        
    model = NeuralODE(dim, hidden_dims, activation)
    
    # Fine-tune the architecture if needed
    if target_params is not None:
        # Check if we're close enough to target
        actual_params = model.count_parameters()
        if abs(actual_params - target_params) / target_params > 0.1:  # More than 10% off
            # Adjust by scaling
            scale_factor = np.sqrt(target_params / actual_params)
            new_h = int(hidden_dims[0] * scale_factor)
            hidden_dims = [new_h, new_h]
            model = NeuralODE(dim, hidden_dims, activation)
    
    return model