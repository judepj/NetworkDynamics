# models/__init__.py

"""
Main interface module for dynamical system modeling with balanced model creation:

This module integrates various model types for dynamical systems modeling and provides:

- create_balanced_models: Factory function that creates three model types with comparable complexity
 * Creates Neural ODE, RNN, and LSTM models with approximately equal parameter counts
 * Takes system dimension and target parameter count as inputs
 * Prints parameter counts for transparency and comparison
 * Returns all models in a convenient dictionary format

The module imports necessary components from submodules:
- Neural ODE models from models.neural_ode
- Recurrent models (RNN/LSTM) from models.recurrent
- Data processing and evaluation utilities from models.utils

This interface simplifies the process of creating comparable models for fair benchmarking
of different approaches to dynamical system modeling. Using models with similar parameter
counts ensures that performance differences are due to model architecture rather than
differences in capacity.
"""


import numpy as np
import torch
from models.neural_ode import create_neural_ode
from models.recurrent import create_recurrent_model
from models.utils import create_sequence_dataset, evaluate_sequence_model, create_node_dataset, count_parameters

# models/__init__.py (continued)
def create_balanced_models(dim, target_params=5000):
    """
    Create models with roughly the same parameter count.
    
    Args:
        dim: Input/output dimension
        target_params: Target number of parameters
        
    Returns:
        Dictionary containing the three model types
    """
    node_model = create_neural_ode(dim, target_params)
    rnn_model = create_recurrent_model(dim, target_params=target_params, model_type='rnn')
    lstm_model = create_recurrent_model(dim, target_params=target_params, model_type='lstm')
    
    # Print parameter counts
    node_params = count_parameters(node_model)
    rnn_params = count_parameters(rnn_model)
    lstm_params = count_parameters(lstm_model)
    
    print(f"Model parameter counts:")
    print(f"Neural ODE: {node_params:,} parameters")
    print(f"RNN: {rnn_params:,} parameters")
    print(f"LSTM: {lstm_params:,} parameters")
    
    return {
        "node": node_model,
        "rnn": rnn_model,
        "lstm": lstm_model
    }