"""
V2 World Model Configuration
All hyperparameters in one place for easy editing.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

# Paths
BASE_DIR = Path("/teamspace/studios/this_studio/robot_world_model")
PREP_DIR = BASE_DIR / "preprocessed"
CKPT_DIR = BASE_DIR / "checkpoints_v2"
CONFIGS_DIR = BASE_DIR / "configs"
RESULTS_DIR = Path(__file__).parent / "results"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"

# Task info
TASK_NAME = "turn_on_the_light_switch"
ROBOT_NAME = "arx5"
CAMERA_NAME = "cam_arm_rgb"

# Data dims
STATE_DIM = 14  # joint (6) + ee pose (7) + gripper (1)
ACTION_DIM = 8   # target ee + gripper

# Model dims
LATENT_DIM = 128  # VAE latent size
S1_HIDDEN = 128  # Phase 1 hidden
S2_HIDDEN = 256  # Phase 2/3 hidden

# Image
IMG_SIZE = 64

# Training split
TRAIN_SPLIT = 0.8

# Phase 1: State GRU
S1_SEQ_LEN = 8
S1_BATCH = 8
S1_LR = 1e-3
S1_EPOCHS = 30
S1_PATIENCE = 7

# Phase 2: VAE
P2_EPOCHS = 8
P2_LR = 1e-3
P2_BETA = 0.001

# Phase 3: World Model
S3_SEQ_LEN = 8
S3_BATCH = 4  # Small batch to avoid OOM
S3_LR = 3e-4
S3_EPOCHS = 40
S3_PATIENCE = 15
ROLLOUT_H = 3  # Use 3 instead of 12 to avoid OOM!

# Loss weights
W_STATE = 1.0
W_IMAGE = 0.05
BETA_TARGET = 0.001
BETA_WARMUP = 15
LAMBDA_LAT = 0.01
IMG_RAMP_EP = 30

# Training
GRAD_CLIP = 1.0
SEED = 42

# Normalization
# IMPORTANT: Data from V1 is pre-normalized!
# Using identity stats (mean=0, std=1) to avoid double-normalization
STATE_MEAN = np.zeros(STATE_DIM, dtype=np.float32)
STATE_STD = np.ones(STATE_DIM, dtype=np.float32)

def get_config():
    return {
        "task": TASK_NAME,
        "robot": ROBOT_NAME,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "latent_dim": LATENT_DIM,
        "s1_hidden": S1_HIDDEN,
        "s2_hidden": S2_HIDDEN,
        "rollout_H": ROLLOUT_H,
        "s1_batch": S1_BATCH,
        "s3_batch": S3_BATCH,
    }