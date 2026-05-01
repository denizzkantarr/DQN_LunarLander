"""
Video Recording Script for Trained DQN Agent on LunarLander-v2

This script records videos of the trained agent playing LunarLander
"""

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import torch
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import DQNAgent


def record_agent_video(model_path, 
                       env_name="LunarLander-v2",
                       num_episodes=2,
                       video_folder="experiments/videos",
                       seed=44):
    """
    Record video of trained agent playing
    
    Args:
        model_path (str): Path to saved model
        env_name (str): Environment name
        num_episodes (int): Number of episodes to record
        video_folder (str): Folder to save videos
        seed (int): Random seed
    
    Returns:
        list: Episode rewards
    """
    
    print("="*70)
    print(f"RECORDING AGENT VIDEO")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Environment: {env_name}")
    print(f"Episodes to record: {num_episodes}")
    print(f"Video folder: {video_folder}")
    print("="*70)
    
    # Create video folder
    os.makedirs(video_folder, exist_ok=True)
    
    # Create environment with video recording
    env = gym.make(env_name, render_mode="rgb_array", max_episode_steps=3000)
    
    # Wrap with video recorder
    env = RecordVideo(
        env, 
        video_folder,
        episode_trigger=lambda x: True,  # Record all episodes
        name_prefix=f"dqn_lunarlander_seed{seed}"
    )
    
    # Create agent with loaded config
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Load checkpoint to get config
    print(f"\nLoading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint.get('config', None)
    
    agent = DQNAgent(state_dim, action_dim, config)
    
    # Load trained model
    agent.load(model_path)
    
    # Set to evaluation mode (no exploration)
    agent.epsilon = 0.0
    
    # Record episodes
    episode_rewards = []
    episode_lengths = []
    
    print(f"\nRecording {num_episodes} episodes...")
    print("-"*70)
    
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed+episode)
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Select action (greedy - no exploration)
            action = agent.select_action(state, training=False)
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Update
            state = next_state
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        print(f"Episode {episode + 1:2d} | "
              f"Reward: {episode_reward:7.2f} | "
              f"Steps: {steps:3d} | "
              f"{'SUCCESS' if episode_reward >= 200 else 'FAILED'}")
    
    env.close()
    
    # Print statistics
    print("-"*70)
    print(f"\nRecording Statistics:")
    print(f"  Mean Reward: {np.mean(episode_rewards):7.2f}")
    print(f"  Std Reward:  {np.std(episode_rewards):7.2f}")
    print(f"  Min Reward:  {np.min(episode_rewards):7.2f}")
    print(f"  Max Reward:  {np.max(episode_rewards):7.2f}")
    print(f"  Success Rate: {sum(r >= 200 for r in episode_rewards) / num_episodes * 100:.1f}%")
    
    print(f"\n{'='*70}")
    print(f"Videos saved to: {video_folder}/")
    print(f"{'='*70}")
    
    return episode_rewards


def evaluate_agent(model_path,
                  env_name="LunarLander-v2",
                  num_episodes=100,
                  seed=44,
                  render=False):
    """
    Evaluate trained agent without recording video
    
    Args:
        model_path (str): Path to saved model
        env_name (str): Environment name
        num_episodes (int): Number of episodes to evaluate
        seed (int): Random seed
        render (bool): Whether to render environment
    
    Returns:
        dict: Evaluation statistics
    """
    
    print("="*70)
    print(f"EVALUATING AGENT")
    print("="*70)
    print(f"Model: {model_path}")
    print(f"Episodes: {num_episodes}")
    print("="*70)
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make(env_name, render_mode=render_mode)
    
    # Create agent with loaded config
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Load checkpoint to get config
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint.get('config', None)
    
    agent = DQNAgent(state_dim, action_dim, config)
    
    # Load model
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration
    
    # Evaluate
    episode_rewards = []
    episode_lengths = []
    successes = 0
    
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed+episode)
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        if episode_reward >= 200:
            successes += 1
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1:3d}/{num_episodes} | "
                  f"Mean Reward: {np.mean(episode_rewards):7.2f}")
    
    env.close()
    
    # Calculate statistics
    stats = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'success_rate': successes / num_episodes * 100,
        'mean_length': np.mean(episode_lengths)
    }
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"Mean Reward: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"Min Reward:  {stats['min_reward']:.2f}")
    print(f"Max Reward:  {stats['max_reward']:.2f}")
    print(f"Success Rate: {stats['success_rate']:.1f}% ({successes}/{num_episodes})")
    print(f"Mean Episode Length: {stats['mean_length']:.1f} steps")
    print("="*70)
    
    return stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Record or evaluate trained DQN agent')
    parser.add_argument('--mode', type=str, default='record', 
                       choices=['record', 'evaluate'],
                       help='Mode: record video or evaluate')
    parser.add_argument('--model', type=str, 
                       default='experiments/models/best_model_seed42.pth',
                       help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    if args.mode == 'record':
        # Record video
        rewards = record_agent_video(
            model_path=args.model,
            num_episodes=args.episodes,
            seed=args.seed
        )
    else:
        # Evaluate
        stats = evaluate_agent(
            model_path=args.model,
            num_episodes=args.episodes,
            seed=args.seed
        )
