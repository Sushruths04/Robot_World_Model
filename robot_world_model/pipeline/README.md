# 🤖 World Model V2 Pipeline

A clean folder-based pipeline for training the Stochastic Latent Simulator on RoboChallenge Table30v2 data.

## 📁 Folder Structure

```
pipeline/
├── configs/           # Configuration files
│   └── config.py       # All hyperparameters
├── scripts/           # Executable scripts
│   ├── 00_setup.py    # Environment check
│   ├── 01_data.py     # Load data
│   ├── 02_phase1.py   # Phase 1: State GRU
│   ├── 03_phase2.py   # Phase 2: VAE
│   ├── 04_phase3.py   # Phase 3: World Model
│   └── 05_eval.py     # Evaluation
├── results/           # Training outputs
│   └── logs/          # Log files
└── checkpoints/      # Model checkpoints
```

## 🚀 Quick Start

```bash
cd /teamspace/studios/this_studio/robot_world_model/pipeline

# Run all steps sequentially
for step in 00 01 02 03 04 05; do
    python scripts/${step}_*.py
done
```

## 📋 Steps

| Step | Script | What it does | GPU | Output |
|-----|--------|-------------|-----|--------|
| 00 | setup.py | Check GPU, env | No | env_status.txt |
| 01 | data.py | Load sequences | No | data_loaded.txt |
| 02 | phase1.py | Train State GRU | Yes | phase1_results.txt |
| 03 | phase2.py | Train VAE | Yes | phase2_results.txt |
| 04 | phase3.py | Train World Model | Yes | phase3_results.txt |
| 05 | eval.py | Evaluation | No | eval_results.txt |

## ⚙️ Configuration

All config in `configs/config.py`:
- `state_dim = 14` - joint positions (6) + ee pose (7) + gripper (1)
- `action_dim = 8` - target ee pose + gripper
- `latent_dim = 128` - VAE latent size
- `s1_hidden = 128` - Phase 1 hidden size
- `s2_hidden = 256` - Phase 2/3 hidden size
- `rollout_H = 3` - prediction horizon (use 3, not 12 to avoid OOM)

## 📊 Results Format

Each step saves results to `results/step_X.txt`:
```
=== PHASE X RESULTS ===
Timestamp: 2024-...
Train samples: 4328
Val samples: 1253
Epoch: 15/30
Best val MSE: 0.00005
EE error: 0.74 cm
```

## 🔧 Data Paths

- Input: `../preprocessed/train_seqs_s1.pt`, `train_seqs_s2.pt`
- Checkpoints: `../checkpoints_v2/phase1_gru.pt`, `phase2_vae.pt`, `world_model_v2_best.pt`

## ⚠️ Common Issues

1. **Normalization**: Data from V1 is pre-normalized. Using identity stats (mean=0, std=1).
2. **OOM**: Reduce `rollout_H` to 3, or `batch_size` to 4.
3. **Model mismatch**: Clear checkpoints to retrain from scratch.

## 📝 License

MIT - RoboChallenge Table30v2