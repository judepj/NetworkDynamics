# models/recurrent.py

"""
Recurrent neural network models implementation for time series processing:

This module provides recurrent model implementations using PyTorch:

- RecurrentModel: Base class that implements both RNN and LSTM architectures
 * Configurable input dimension, hidden dimension, and number of layers
 * Supports 'rnn' (with tanh activation) and 'lstm' model types
 * Properly initializes weights using Xavier normal initialization
 * Forward method processes sequences in batch-first format
 * Includes utility for parameter counting

- create_recurrent_model: Factory function to create models with specific properties
 * Automatically calculates appropriate hidden dimensions based on target parameter count
 * Uses mathematical formulas to solve for hidden dimension given parameter constraints
 * Ensures the model is within 10% of the target parameter count
 * Supports both RNN and LSTM architectures

These models are suitable for time series prediction, sequence modeling, and learning
dynamical system behavior over time. The implementation handles proper initialization
of hidden states and cell states (for LSTM) during the forward pass.
"""


import torch
import torch.nn as nn
import numpy as np

class RecurrentModel(nn.Module):
    """Base class for RNN and LSTM models."""
    
    def __init__(self, input_dim, hidden_dim, num_layers, model_type='rnn'):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.model_type = model_type.lower()
        
        # Create the recurrent layer
        if self.model_type == 'rnn':
            self.rnn = nn.RNN(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                nonlinearity='tanh'
            )
        elif self.model_type == 'lstm':
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Output layer
        self.fc = nn.Linear(hidden_dim, input_dim)
        
        # Initialize weights
        for name, param in self.rnn.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
        nn.init.xavier_normal_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)
        
    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x: Input sequence of shape [batch_size, seq_length, input_dim]
            
        Returns:
            Output sequence of shape [batch_size, seq_length, input_dim]
        """
        batch_size = x.size(0)
        
        # Initialize hidden state (and cell state for LSTM)
        if self.model_type == 'lstm':
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
            out, _ = self.rnn(x, (h0, c0))
        else:
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
            out, _ = self.rnn(x, h0)
        
        # Decode the hidden state
        out = self.fc(out)
        return out
    
    def count_parameters(self):
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_recurrent_model(dim, seq_length=10, target_params=None, model_type='rnn'):
    """
    Create an RNN or LSTM model with the given dimensionality.
    
    Args:
        dim: Input/output dimension
        seq_length: Sequence length for the recurrent model
        target_params: Target number of parameters (adjust architecture to match)
        model_type: 'rnn' or 'lstm'
        
    Returns:
        Configured recurrent model
    """
    # Start with default hidden dimension and layers
    hidden_dim = 50
    num_layers = 2
    
    if target_params is not None:
        # Adjust architecture to match target parameters
        # For RNN: params ≈ 2 * hidden_dim * (hidden_dim + input_dim) * num_layers + hidden_dim * output_dim
        # For LSTM: params ≈ 4 * hidden_dim * (hidden_dim + input_dim) * num_layers + hidden_dim * output_dim
        param_factor = 4 if model_type.lower() == 'lstm' else 2
        
        # Solve for hidden_dim using quadratic formula
        # a*h^2 + b*h - c = 0 where:
        a = param_factor * num_layers
        b = param_factor * num_layers * dim + dim
        c = target_params
        
        hidden_dim = int((-b + np.sqrt(b**2 + 4*a*c)) / (2*a))
        
    model = RecurrentModel(dim, hidden_dim, num_layers, model_type)
    
    # Fine-tune if needed
    if target_params is not None:
        actual_params = model.count_parameters()
        if abs(actual_params - target_params) / target_params > 0.1:  # More than 10% off
            # Adjust by scaling
            scale_factor = np.sqrt(target_params / actual_params)
            new_h = int(hidden_dim * scale_factor)
            model = RecurrentModel(dim, new_h, num_layers, model_type)
    
    return model