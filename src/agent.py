"""
Deep Q-Network (DQN) Agent for LunarLander-v3

This module implements the DQN agent with:
- Experience replay
- Target network
- Epsilon-greedy exploration
- Double DQN (optional)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.network import DQN_Network
from src.buffer import ReplayBuffer


class DQNAgent:
    """
    DQN Agent with Experience Replay and Target Network
    
    Key Components:
    1. Policy Network (Q-network): Used for action selection and training
    2. Target Network: Provides stable target Q-values
    3. Experience Replay Buffer: Stores and samples transitions
    4. Epsilon-Greedy Exploration: Balances exploration vs exploitation
    """
    
    def __init__(self, state_dim=8, action_dim=4, config=None):
        """
        Initialize DQN agent
        
        Args:
            state_dim (int): State space dimension
            action_dim (int): Action space dimension
            config (dict): Hyperparameters configuration
        """
        # Default hyperparameters
        self.default_config = {
            'learning_rate': 1e-3,
            'gamma': 0.99,
            'epsilon_start': 1.0,
            'epsilon_end': 0.01,
            'epsilon_decay': 0.995,
            'buffer_capacity': 100000,
            'batch_size': 64,
            'target_update_freq': 10,
            'hidden_dim': 128,
            'use_double_dqn': True
        }
        
        # Override with provided config
        if config is not None:
            self.default_config.update(config)
        self.config = self.default_config
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # State and action dimensions
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Create policy network and target network
        self.policy_net = DQN_Network(
            state_dim, 
            action_dim, 
            self.config['hidden_dim']
        ).to(self.device)
        
        self.target_net = DQN_Network(
            state_dim,
            action_dim,
            self.config['hidden_dim']
        ).to(self.device)
        
        # Initialize target network with policy network weights
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network is only for inference
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Loss function
        self.criterion = nn.SmoothL1Loss()  # Huber loss
        
        # Replay buffer
        self.buffer = ReplayBuffer(
            capacity=self.config['buffer_capacity'],
            device=self.device
        )
        
        # Exploration parameters
        self.epsilon = self.config['epsilon_start']
        self.epsilon_end = self.config['epsilon_end']
        self.epsilon_decay = self.config['epsilon_decay']
        
        # Training statistics
        self.training_steps = 0
        self.episode_count = 0
    
    def select_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy
        
        Args:
            state (np.array): Current state
            training (bool): Whether in training mode (uses epsilon-greedy)
        
        Returns:
            int: Selected action
        """
        # Convert state to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        if training and np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, self.action_dim)
        else:
            # Exploit: greedy action from policy network
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """
        Store transition in replay buffer
        
        Args:
            state (np.array): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.array): Next state
            done (bool): Whether episode terminated
        """
        self.buffer.push(state, action, reward, next_state, done)
    
    def train_step(self):
        """
        Perform one training step (one gradient update)
        
        Returns:
            float: Loss value for this training step
        """
        # Check if buffer has enough samples
        if not self.buffer.is_ready(self.config['batch_size']):
            return None
        
        # Sample mini-batch from replay buffer
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.config['batch_size']
        )
        
        # Compute current Q-values
        # Q(s, a) for actions taken
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values
        with torch.no_grad():
            if self.config['use_double_dqn']:
                # Double DQN: use policy network to select action,
                # target network to evaluate Q-value
                next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                # Standard DQN: use target network for both
                next_q_values = self.target_net(next_states).max(1, keepdim=True)[0]
            
            # Target: r + γ * max_a' Q(s', a') * (1 - done)
            target_q_values = rewards.unsqueeze(1) + \
                            self.config['gamma'] * next_q_values * (1 - dones.unsqueeze(1))
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        
        self.optimizer.step()
        
        self.training_steps += 1
        
        return loss.item()
    
    def update_target_network(self):
        """
        Update target network by copying weights from policy network
        
        This is done periodically (every target_update_freq episodes)
        to provide stable target Q-values during training
        """
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """
        Decay exploration rate (epsilon) after each episode
        
        Epsilon decay strategy: Exponential decay
        epsilon = epsilon * epsilon_decay, until reaching epsilon_end
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath):
        """
        Save agent's policy network
        
        Args:
            filepath (str): Path to save model
        """
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
            'config': self.config
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath):
        """
        Load agent's policy network
        
        Args:
            filepath (str): Path to load model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_steps = checkpoint['training_steps']
        print(f"Model loaded from {filepath}")
    
    def get_stats(self):
        """
        Get agent statistics
        
        Returns:
            dict: Agent statistics
        """
        return {
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
            'buffer_size': len(self.buffer),
            'buffer_utilization': self.buffer.get_stats()['utilization']
        }


if __name__ == "__main__":
    # Test the DQN agent
    print("="*60)
    print("DQN AGENT TEST")
    print("="*60)
    
    # Create agent
    config = {
        'learning_rate': 1e-3,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'batch_size': 32,
        'hidden_dim': 128
    }
    
    agent = DQNAgent(state_dim=8, action_dim=4, config=config)
    
    print(f"\nAgent Configuration:")
    for key, value in agent.config.items():
        print(f"  {key}: {value}")
    
    # Test action selection
    print(f"\nTest Action Selection:")
    test_state = np.random.randn(8)
    action = agent.select_action(test_state, training=True)
    print(f"  Epsilon: {agent.epsilon:.3f}")
    print(f"  Selected action: {action}")
    
    # Add some experiences to buffer
    print(f"\nAdding experiences to buffer...")
    for i in range(100):
        state = np.random.randn(8)
        action = np.random.randint(0, 4)
        reward = np.random.randn()
        next_state = np.random.randn(8)
        done = False
        agent.store_transition(state, action, reward, next_state, done)
    
    print(f"  Buffer size: {len(agent.buffer)}")
    
    # Test training step
    if agent.buffer.is_ready(config['batch_size']):
        print(f"\nPerforming training step...")
        loss = agent.train_step()
        print(f"  Training loss: {loss:.4f}")
    
    # Test epsilon decay
    print(f"\nTest Epsilon Decay:")
    print(f"  Initial epsilon: {agent.epsilon:.4f}")
    for i in range(5):
        agent.decay_epsilon()
        print(f"  After decay {i+1}: {agent.epsilon:.4f}")
    
    # Get agent stats
    stats = agent.get_stats()
    print(f"\nAgent Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print("\n" + "="*60)
    print("DQN AGENT TEST COMPLETE!")
    print("="*60)
