# models/utils.py

"""
Utilities for sequence data processing and model evaluation in time series forecasting:

This module provides essential utilities for working with sequence models:

- create_sequence_dataset: Prepares time series data for recurrent model training
 * Converts time series into overlapping sequences for next-step prediction
 * Creates input-target pairs where targets are shifted by one timestep
 * Returns a PyTorch DataLoader with configurable batch size and shuffling options

- evaluate_sequence_model: Performs iterative forecasting with trained sequence models
 * Takes an initial sequence and generates future predictions step-by-step
 * Feeds each prediction back into the model for multi-step forecasting
 * Handles proper tensor dimensionality and batching requirements
 * Returns the full trajectory of predictions

- count_parameters: Utility function to count trainable parameters in any model
 * Helps assess model complexity and compare different architectures

These utilities facilitate the end-to-end workflow of preparing data, training models,
and evaluating predictions for sequence modeling tasks. The module handles proper
tensor conversions and maintains compatibility with PyTorch's data pipeline.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import random

def create_sequence_dataset(data, seq_length, batch_size=32, shuffle=True):
    """
    Create a dataset of sequences for training recurrent models.
    
    Args:
        data: Data array of shape [time_steps, dimensions]
        seq_length: Length of each sequence
        batch_size: Batch size for DataLoader
        shuffle: Whether to shuffle the data
        
    Returns:
        DataLoader with batches of sequences
    """
    xs, ys = [], []
    
    # Create sequences
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+1:i+seq_length+1]  # Next step prediction
        xs.append(x)
        ys.append(y)
    
    # Convert to tensors
    xs = torch.tensor(np.array(xs), dtype=torch.float32)
    ys = torch.tensor(np.array(ys), dtype=torch.float32)
    
    # Create dataset and dataloader
    dataset = TensorDataset(xs, ys)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return dataloader

def evaluate_sequence_model(model, initial_seq, n_steps):
    """
    Generate predictions from a sequence model by feeding previous predictions.
    
    Args:
        model: Trained sequence model (RNN/LSTM)
        initial_seq: Initial sequence to start prediction from
        n_steps: Number of steps to predict
        
    Returns:
        Array of predictions with shape [n_steps, dimensions]
    """
    model.eval()
    with torch.no_grad():
        # Convert initial sequence to tensor
        curr_seq = torch.tensor(initial_seq, dtype=torch.float32)
        if len(curr_seq.shape) == 2:  # [seq_len, dim]
            curr_seq = curr_seq.unsqueeze(0)  # Add batch dimension
        
        predictions = [curr_seq[0, 0]]  # Start with first point
        
        # Generate predictions step by step
        for i in range(1, n_steps):
            # Get prediction for next step
            output = model(curr_seq)
            next_point = output[0, -1]  # Take last prediction
            
            # Store prediction
            predictions.append(next_point)
            
            # Update sequence for next prediction (shift window and add new prediction)
            curr_seq = torch.cat([curr_seq[:, 1:], next_point.unsqueeze(0).unsqueeze(0)], dim=1)
        
        # Stack all predictions
        return torch.stack(predictions, dim=0).numpy()



def create_node_dataset(t_tensor, normalized_tensor, batch_size=32, 
                       overlap_ratio=None, n_bootstrap=None, shuffle=True):
    """Create dataset of batched segments for Neural ODE training.
    
    Args:
        t_tensor: Time points tensor [total_time]
        normalized_tensor: Full trajectory tensor [total_time, dimension]
        batch_size: Number of segments to create (default: 32)
        overlap_ratio: How much segments should overlap, 0 to 1 (default: None)
        n_bootstrap: Number of bootstrap samples (default: None)
        shuffle: Whether to shuffle the batches (default: True)
    
    Returns:
        List of tuples (t_batch, y_batch, y0_batch) where:
        - t_batch: Time points for this segment
        - y_batch: True trajectory for this segment
        - y0_batch: Initial condition for this segment
    """
    total_time = len(t_tensor)
    segment_length = total_time // batch_size
    
    # Create base segments
    segments = []
    for i in range(0, total_time - segment_length, segment_length):
        t_batch = t_tensor[i:i+segment_length]
        y_batch = normalized_tensor[i:i+segment_length]
        y0_batch = normalized_tensor[i]
        segments.append((t_batch, y_batch, y0_batch))
    
    # Shuffle if requested
    if shuffle:
        random.shuffle(segments)
    
    return segments


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

