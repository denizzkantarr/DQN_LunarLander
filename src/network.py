"""
Deep Q-Network (DQN) Architecture for LunarLander-v3

This module contains the neural network architecture for DQN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DQN_Network(nn.Module):
    """
    Deep Q-Network for LunarLander-v3
    
    Architecture:
    - Input Layer: 8 dimensions (state space)
    - Hidden Layer 1: 128 neurons with ReLU activation
    - Hidden Layer 2: 128 neurons with ReLU activation  
    - Output Layer: 4 neurons (Q-values for each action)
    
    Total Parameters: ~17,000
    """
    
    def __init__(self, state_dim=8, action_dim=4, hidden_dim=128):
        """
        Initialize the DQN network
        
        Args:
            state_dim (int): Dimension of state space (default: 8)
            action_dim (int): Number of actions (default: 4)
            hidden_dim (int): Number of neurons in hidden layers (default: 128)
        """
        super(DQN_Network, self).__init__()
        
        # Network layers
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # Initialize weights using He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using He initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state):
        """
        Forward pass through the network
        
        Args:
            state (torch.Tensor): State tensor of shape (batch_size, state_dim)
        
        Returns:
            torch.Tensor: Q-values for each action, shape (batch_size, action_dim)
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        
        return q_values
    
    def get_action(self, state, epsilon=0.0):
        """
        Select action using epsilon-greedy policy
        
        Args:
            state (torch.Tensor): State tensor
            epsilon (float): Exploration rate (default: 0.0 for greedy)
        
        Returns:
            int: Selected action
        """
        if torch.rand(1).item() < epsilon:
            # Explore: random action
            return torch.randint(0, 4, (1,)).item()
        else:
            # Exploit: greedy action
            with torch.no_grad():
                q_values = self.forward(state)
                return q_values.argmax().item()


def count_parameters(model):
    """
    Count total number of trainable parameters in the model
    
    Args:
        model (nn.Module): PyTorch model
    
    Returns:
        int: Total number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the network
    print("="*60)
    print("DQN NETWORK ARCHITECTURE TEST")
    print("="*60)
    
    # Create network
    network = DQN_Network()
    print(f"\nNetwork Architecture:")
    print(network)
    
    # Count parameters
    total_params = count_parameters(network)
    print(f"\nTotal Trainable Parameters: {total_params:,}")
    
    # Test forward pass
    batch_size = 32
    state = torch.randn(batch_size, 8)
    q_values = network(state)
    
    print(f"\nTest Forward Pass:")
    print(f"  Input shape: {state.shape}")
    print(f"  Output shape: {q_values.shape}")
    print(f"  Sample Q-values: {q_values[0]}")
    
    # Test action selection
    single_state = torch.randn(1, 8)
    action_greedy = network.get_action(single_state, epsilon=0.0)
    action_explore = network.get_action(single_state, epsilon=1.0)
    
    print(f"\nTest Action Selection:")
    print(f"  Greedy action (ε=0.0): {action_greedy}")
    print(f"  Random action (ε=1.0): {action_explore}")
    
    print("\n" + "="*60)
    print("NETWORK TEST COMPLETE!")
    print("="*60)
