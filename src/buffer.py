"""
Experience Replay Buffer for DQN

This module implements the replay buffer that stores and samples experiences
for training the DQN agent.
"""

import numpy as np
import torch
from collections import deque, namedtuple
import random

# Define Experience tuple
Experience = namedtuple('Experience', 
                       ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN
    
    Stores transitions (state, action, reward, next_state, done) and samples
    random mini-batches for training. This breaks temporal correlations in
    the data and improves training stability.
    
    Buffer Type: Uniform Random Sampling
    Data Structure: Double-ended queue (deque) with fixed capacity
    """
    
    def __init__(self, capacity=100000, device='cpu'):
        """
        Initialize the replay buffer
        
        Args:
            capacity (int): Maximum number of experiences to store
            device (str): Device to store tensors ('cpu' or 'cuda')
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        self.device = device
    
    def push(self, state, action, reward, next_state, done):
        """
        Add a new experience to the buffer
        
        Args:
            state (np.array): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.array): Next state
            done (bool): Whether episode terminated
        """
        experience = Experience(state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """
        Sample a random mini-batch of experiences
        
        Sampling Strategy: Uniform random sampling without replacement
        
        Args:
            batch_size (int): Number of experiences to sample
        
        Returns:
            tuple: (states, actions, rewards, next_states, dones) as torch tensors
        """
        # Random sampling without replacement
        experiences = random.sample(self.buffer, batch_size)
        
        # Convert to torch tensors
        states = torch.FloatTensor(
            np.array([e.state for e in experiences])
        ).to(self.device)
        
        actions = torch.LongTensor(
            np.array([e.action for e in experiences])
        ).to(self.device)
        
        rewards = torch.FloatTensor(
            np.array([e.reward for e in experiences])
        ).to(self.device)
        
        next_states = torch.FloatTensor(
            np.array([e.next_state for e in experiences])
        ).to(self.device)
        
        dones = torch.FloatTensor(
            np.array([e.done for e in experiences], dtype=np.float32)
        ).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return current size of buffer"""
        return len(self.buffer)
    
    def is_ready(self, batch_size):
        """
        Check if buffer has enough experiences for sampling
        
        Args:
            batch_size (int): Required batch size
        
        Returns:
            bool: True if buffer size >= batch_size
        """
        return len(self.buffer) >= batch_size
    
    def clear(self):
        """Clear all experiences from buffer"""
        self.buffer.clear()
    
    def get_stats(self):
        """
        Get buffer statistics
        
        Returns:
            dict: Buffer statistics including size, capacity, utilization
        """
        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'utilization': len(self.buffer) / self.capacity * 100
        }


if __name__ == "__main__":
    # Test the replay buffer
    print("="*60)
    print("REPLAY BUFFER TEST")
    print("="*60)
    
    # Create buffer
    buffer = ReplayBuffer(capacity=1000)
    print(f"\nBuffer initialized:")
    print(f"  Capacity: {buffer.capacity}")
    print(f"  Initial size: {len(buffer)}")
    
    # Add some random experiences
    print(f"\nAdding 500 random experiences...")
    for i in range(500):
        state = np.random.randn(8)
        action = np.random.randint(0, 4)
        reward = np.random.randn()
        next_state = np.random.randn(8)
        done = np.random.random() < 0.1  # 10% chance of done
        
        buffer.push(state, action, reward, next_state, done)
    
    print(f"  Buffer size after adding: {len(buffer)}")
    
    # Test sampling
    batch_size = 32
    if buffer.is_ready(batch_size):
        print(f"\nSampling batch of size {batch_size}...")
        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        
        print(f"  States shape: {states.shape}")
        print(f"  Actions shape: {actions.shape}")
        print(f"  Rewards shape: {rewards.shape}")
        print(f"  Next states shape: {next_states.shape}")
        print(f"  Dones shape: {dones.shape}")
        
        print(f"\n  Sample data:")
        print(f"    State[0]: {states[0]}")
        print(f"    Action[0]: {actions[0].item()}")
        print(f"    Reward[0]: {rewards[0].item():.4f}")
        print(f"    Done[0]: {dones[0].item()}")
    
    # Test buffer statistics
    stats = buffer.get_stats()
    print(f"\nBuffer Statistics:")
    print(f"  Size: {stats['size']}")
    print(f"  Capacity: {stats['capacity']}")
    print(f"  Utilization: {stats['utilization']:.1f}%")
    
    # Test overflow (buffer should maintain max capacity)
    print(f"\nTesting buffer overflow...")
    for i in range(600):  # Add 600 more (total 1100 > capacity)
        state = np.random.randn(8)
        buffer.push(state, 0, 0.0, state, False)
    
    print(f"  Buffer size after overflow: {len(buffer)} (max: {buffer.capacity})")
    
    print("\n" + "="*60)
    print("REPLAY BUFFER TEST COMPLETE!")
    print("="*60)
