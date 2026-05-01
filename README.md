# DQN LunarLander - CENG 685 Assignment

Deep Q-Network implementation for LunarLander-v2 with multi-seed training and comprehensive evaluation.

## Project Structure
```
CENG685/
├── src/
│   ├── __init__.py
│   ├── network.py          # DQN Network (MLP: 8→128→128→4)
│   ├── buffer.py           # Replay Buffer (100K capacity)
│   └── agent.py            # DQN Agent (Double DQN)
├── train.py                # Training script
├── record_video.py         # Video recording script
├── evaluate_random.py      # Random baseline evaluation
├── analyze_results.py      # Multi-seed analysis
├── requirements.txt        # Python dependencies
├── experiments/
│   ├── models/             # Trained models (3 seeds)
│   ├── videos/             # Gameplay videos
│   ├── multi_seed_summary.json
│   └── random_baseline_results.json
└── results/
    └── plots/              # Training curves and comparisons
```

## Setup

### 1. Create virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Train model (single seed):
```bash
python train.py --seed 42 --episodes 300
```

### 4. Train multiple seeds:
```bash
python train.py --seed 42 --episodes 300
python train.py --seed 43 --episodes 300
python train.py --seed 44 --episodes 300
```

### 5. Evaluate random baseline:
```bash
python evaluate_random.py
```

### 6. Analyze multi-seed results:
```bash
python analyze_results.py
```

### 7. Record gameplay video:
```bash
python record_video.py --episodes 5
```

## Results

### Multi-Seed Training (300 episodes each)
- **Seed 42:** Final avg reward: -42.39
- **Seed 43:** Final avg reward: -38.67
- **Seed 44:** Final avg reward: -27.37 (best)
- **Mean across seeds:** -36.14 ± 6.39

### Random Baseline
- **Mean reward:** -181.28 ± 107.37
- **Improvement:** +145.14 points over random

### Hyperparameters
- Learning rate: 5e-4
- Gamma: 0.99
- Epsilon decay: 0.995 (1.0 → 0.01)
- Batch size: 64
- Buffer size: 100,000
- Target update: Every 10 episodes

## Files

### Models
- `experiments/models/best_model_seed42.pth` - Best performing checkpoint (seed 42)
- `experiments/models/best_model_seed43.pth` - Best performing checkpoint (seed 43)
- `experiments/models/best_model_seed44.pth` - Best performing checkpoint (seed 44)
- `experiments/models/final_model_seed*.pth` - Final episode checkpoints

### Results
- `experiments/multi_seed_summary.json` - Aggregate statistics
- `experiments/random_baseline_results.json` - Random agent performance
- `results/plots/` - Training curves and comparison plots

## Requirements
- Python 3.9+
- PyTorch
- Gymnasium[box2d]
- NumPy
- Matplotlib

See `requirements.txt` for complete list.

## Author
Deniz Kantar (202571026)
Esra Çakar (202471213)
Özge Topal (202571214)
CENG 685 - Reinforcement Learning
Çankaya University