"""
Analyze results from multiple training runs
"""

import json
import numpy as np
import matplotlib.pyplot as plt

# Results from training
results = {
    'random': {'mean': -181.28, 'std': 107.37},
    'seed_42': {'final_avg': -42.39, 'best_avg': -40.36},
    'seed_43': {'final_avg': -38.67, 'best_avg': -38.04},
    'seed_44': {'final_avg': -27.37, 'best_avg': -27.37},
}

# Calculate statistics
trained_finals = [results['seed_42']['final_avg'], 
                  results['seed_43']['final_avg'], 
                  results['seed_44']['final_avg']]

trained_bests = [results['seed_42']['best_avg'], 
                 results['seed_43']['best_avg'], 
                 results['seed_44']['best_avg']]

print("="*70)
print("MULTI-SEED TRAINING ANALYSIS")
print("="*70)
print(f"\nRandom Agent Baseline:")
print(f"  Mean Reward: {results['random']['mean']:.2f} ± {results['random']['std']:.2f}")

print(f"\nTrained Agent (3 seeds):")
print(f"  Seed 42 - Final: {results['seed_42']['final_avg']:.2f}, Best: {results['seed_42']['best_avg']:.2f}")
print(f"  Seed 43 - Final: {results['seed_43']['final_avg']:.2f}, Best: {results['seed_43']['best_avg']:.2f}")
print(f"  Seed 44 - Final: {results['seed_44']['final_avg']:.2f}, Best: {results['seed_44']['best_avg']:.2f}")

print(f"\nAggregate Statistics (Final Avg):")
print(f"  Mean:   {np.mean(trained_finals):.2f}")
print(f"  Std:    {np.std(trained_finals):.2f}")
print(f"  Min:    {np.min(trained_finals):.2f}")
print(f"  Max:    {np.max(trained_finals):.2f}")

print(f"\nAggregate Statistics (Best Avg):")
print(f"  Mean:   {np.mean(trained_bests):.2f}")
print(f"  Std:    {np.std(trained_bests):.2f}")
print(f"  Min:    {np.min(trained_bests):.2f}")
print(f"  Max:    {np.max(trained_bests):.2f}")

improvement_from_random = np.mean(trained_finals) - results['random']['mean']
print(f"\nImprovement over Random Agent: {improvement_from_random:+.2f} points")
print("="*70)

# Save summary
summary = {
    'random_baseline': results['random'],
    'trained_seeds': {
        'seed_42': results['seed_42'],
        'seed_43': results['seed_43'],
        'seed_44': results['seed_44'],
    },
    'aggregate_final': {
        'mean': float(np.mean(trained_finals)),
        'std': float(np.std(trained_finals)),
        'min': float(np.min(trained_finals)),
        'max': float(np.max(trained_finals)),
    },
    'aggregate_best': {
        'mean': float(np.mean(trained_bests)),
        'std': float(np.std(trained_bests)),
        'min': float(np.min(trained_bests)),
        'max': float(np.max(trained_bests)),
    },
    'improvement': float(improvement_from_random)
}

with open('experiments/multi_seed_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("\n✅ Summary saved to: experiments/multi_seed_summary.json")

# Create comparison plot
fig, ax = plt.subplots(figsize=(10, 6))

seeds = ['Seed 42', 'Seed 43', 'Seed 44', 'Mean']
finals = trained_finals + [np.mean(trained_finals)]
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

bars = ax.bar(seeds, finals, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

# Add random baseline line
ax.axhline(y=results['random']['mean'], color='gray', linestyle='--', 
           linewidth=2, label=f"Random Baseline ({results['random']['mean']:.1f})")

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 5,
            f'{height:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Average Reward (100 episodes)', fontsize=12, fontweight='bold')
ax.set_title('DQN Training Results: Multi-Seed Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([results['random']['mean'] - 20, max(finals) + 20])

plt.tight_layout()
plt.savefig('results/plots/multi_seed_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Comparison plot saved to: results/plots/multi_seed_comparison.png")

plt.close()
