"""
Random Agent Baseline for LunarLander-v2
Evaluates a random policy to establish baseline performance
"""

import gymnasium as gym
import numpy as np
import time

def evaluate_random_agent(env_name="LunarLander-v2", 
                         num_episodes=100, 
                         seed=42):
    """
    Evaluate random agent
    
    Args:
        env_name: Environment name
        num_episodes: Number of episodes to evaluate
        seed: Random seed
    
    Returns:
        dict: Statistics
    """
    
    print("="*70)
    print("EVALUATING RANDOM AGENT BASELINE")
    print("="*70)
    print(f"Environment: {env_name}")
    print(f"Episodes: {num_episodes}")
    print(f"Seed: {seed}")
    print("="*70)
    
    # Create environment
    env = gym.make(env_name)
    
    # Set random seed
    np.random.seed(seed)
    
    episode_rewards = []
    episode_lengths = []
    
    start_time = time.time()
    
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed+episode)
        episode_reward = 0
        steps = 0
        done = False
        
        while not done:
            # Random action
            action = env.action_space.sample()
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            steps += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1:3d}/{num_episodes} | "
                  f"Mean Reward: {np.mean(episode_rewards):7.2f}")
    
    env.close()
    
    elapsed_time = time.time() - start_time
    
    # Calculate statistics
    stats = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'total_time': elapsed_time
    }
    
    # Print results
    print("\n" + "="*70)
    print("RANDOM AGENT RESULTS")
    print("="*70)
    print(f"Mean Reward:    {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    print(f"Min Reward:     {stats['min_reward']:.2f}")
    print(f"Max Reward:     {stats['max_reward']:.2f}")
    print(f"Mean Length:    {stats['mean_length']:.1f} steps")
    print(f"Total Time:     {stats['total_time']:.2f} seconds")
    print("="*70)
    
    return stats


if __name__ == "__main__":
    stats = evaluate_random_agent(
        env_name="LunarLander-v2",
        num_episodes=100,
        seed=42
    )
    
    # Save results
    import json
    with open('experiments/random_baseline_results.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n✅ Results saved to: experiments/random_baseline_results.json")
