"""
Training Loop for DQN on LunarLander-v2

This script trains the DQN agent on LunarLander-v2 environment
"""

import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import deque
import time
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import DQNAgent


def train_dqn(env_name="LunarLander-v2", 
              num_episodes=300,
              max_steps=1000,
              target_update_freq=10,
              save_freq=50,
              seed=44,
              config=None):
    """
    Train DQN agent on specified environment
    
    Args:
        env_name (str): Gymnasium environment name
        num_episodes (int): Number of episodes to train
        max_steps (int): Maximum steps per episode
        target_update_freq (int): Update target network every N episodes
        save_freq (int): Save model every N episodes
        seed (int): Random seed for reproducibility
        config (dict): Agent configuration
    
    Returns:
        tuple: (agent, episode_rewards, episode_losses)
    """
    
    # Set random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create environment
    env = gym.make(env_name)
    env.reset(seed=seed)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print("="*70)
    print(f"TRAINING DQN ON {env_name}")
    print("="*70)
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Number of episodes: {num_episodes}")
    print(f"Random seed: {seed}")
    print("="*70)
    
    # Create agent
    agent = DQNAgent(state_dim, action_dim, config)
    
    # Training statistics
    episode_rewards = []
    episode_lengths = []
    episode_losses = []
    recent_rewards = deque(maxlen=100)
    
    # Best model tracking
    best_avg_reward = -float('inf')
    
    # Training loop
    start_time = time.time()
    
    for episode in range(1, num_episodes + 1):
        # Reset environment
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        
        for step in range(max_steps):
            # Select action
            action = agent.select_action(state, training=True)
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.train_step()
            if loss is not None:
                episode_loss.append(loss)
            
            # Update state
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
        
        # Record statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(step + 1)
        recent_rewards.append(episode_reward)
        
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        episode_losses.append(avg_loss)
        
        # Calculate running average
        avg_reward = np.mean(recent_rewards)
        
        # Save best model
        if avg_reward > best_avg_reward and episode >= 100:
            best_avg_reward = avg_reward
            agent.save(f"experiments/models/best_model_seed{seed}.pth")
        
        # Save checkpoint
        if episode % save_freq == 0:
            agent.save(f"experiments/models/checkpoint_ep{episode}_seed{seed}.pth")
        
        # Print progress
        if episode % 10 == 0:
            elapsed_time = time.time() - start_time
            print(f"Episode {episode:4d} | "
                  f"Reward: {episode_reward:7.2f} | "
                  f"Avg(100): {avg_reward:7.2f} | "
                  f"Loss: {avg_loss:6.4f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Buffer: {len(agent.buffer):5d} | "
                  f"Time: {elapsed_time:.0f}s")
        
        # Check if solved
        if avg_reward >= 200 and episode >= 100:
            print("\n" + "="*70)
            print(f"SOLVED! Average reward over 100 episodes: {avg_reward:.2f}")
            print(f"Solved in {episode} episodes!")
            print("="*70)
            agent.save(f"experiments/models/solved_model_seed{seed}.pth")
            break
    
    # Training complete
    total_time = time.time() - start_time
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print(f"Total episodes: {len(episode_rewards)}")
    print(f"Total training time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"Best average reward (100 eps): {best_avg_reward:.2f}")
    print("="*70)
    
    # Save final model
    agent.save(f"experiments/models/final_model_seed{seed}.pth")
    
    env.close()
    
    return agent, episode_rewards, episode_losses, episode_lengths


def plot_training_results(episode_rewards, episode_losses, seed, save_path="results/plots"):
    """
    Plot training results
    
    Args:
        episode_rewards (list): Episode rewards
        episode_losses (list): Episode losses
        seed (int): Random seed used
        save_path (str): Directory to save plots
    """
    os.makedirs(save_path, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Episode rewards
    axes[0, 0].plot(episode_rewards, alpha=0.6, linewidth=0.5)
    axes[0, 0].plot(moving_average(episode_rewards, 100), linewidth=2, label='MA(100)')
    axes[0, 0].axhline(y=200, color='r', linestyle='--', label='Solved Threshold')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title(f'Training Rewards (Seed {seed})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Training loss
    axes[0, 1].plot(episode_losses, alpha=0.6, linewidth=0.5)
    axes[0, 1].plot(moving_average(episode_losses, 100), linewidth=2, label='MA(100)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title(f'Training Loss (Seed {seed})')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Running average reward
    running_avg = [np.mean(episode_rewards[max(0, i-100):i+1]) 
                   for i in range(len(episode_rewards))]
    axes[1, 0].plot(running_avg, linewidth=2)
    axes[1, 0].axhline(y=200, color='r', linestyle='--', label='Solved Threshold')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Average Reward (100 episodes)')
    axes[1, 0].set_title(f'Running Average Reward (Seed {seed})')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Reward distribution
    axes[1, 1].hist(episode_rewards, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(x=200, color='r', linestyle='--', label='Solved Threshold')
    axes[1, 1].set_xlabel('Reward')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title(f'Reward Distribution (Seed {seed})')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/training_results_seed{seed}.png", dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}/training_results_seed{seed}.png")
    plt.close()


def moving_average(data, window_size):
    """Calculate moving average"""
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')


if __name__ == "__main__":
    # Optimized hyperparameters for faster convergence
    config = {
        'learning_rate': 1e-3,  # Increased for faster learning
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.997,  # Slower decay
        'buffer_capacity': 50000,  # Smaller buffer
        'batch_size': 128,  # Larger batch
        'target_update_freq': 5,  # More frequent updates
        'hidden_dim': 256,  # Larger network
        'use_double_dqn': True
    }
    
    # Train agent (100 episodes with optimized hyperparameters)
    agent, rewards, losses, lengths = train_dqn(
        env_name="LunarLander-v2",
        num_episodes=300,
        max_steps=1000,
        target_update_freq=5,
        save_freq=25,
        seed=44,
        config=config
    )
    
    # Plot results
    plot_training_results(rewards, losses, seed=44)
    
    print("\nTraining complete! Check experiments/models/ for saved models.")
    print("Check results/plots/ for training plots.")
