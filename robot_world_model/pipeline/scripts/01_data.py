"""
Step 01: Load Data
Load preprocessed sequences and create dataloaders
"""
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from datetime import datetime
import json

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.config import (
    PREP_DIR, CKPT_DIR, RESULTS_DIR, CHECKPOINT_DIR,
    STATE_DIM, ACTION_DIM, STATE_MEAN, STATE_STD,
    S1_BATCH, S3_BATCH, TRAIN_SPLIT, SEED
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def log(msg):
    print(msg)
    with open(RESULTS_DIR / "01_data.txt", "a") as f:
        f.write(msg + "\n")

log(f"=== DATA LOADING ===")
log(f"Timestamp: {datetime.now()}")
log("")

# Robodataset
class RoboDataset(Dataset):
    def __init__(self, seqs, mean, std):
        self.seqs = seqs
        self.mean = mean
        self.std = std
    
    def __len__(self):
        return len(self.seqs)
    
    def __getitem__(self, idx):
        s, a, imgs = self.seqs[idx]
        
        # Normalize
        s_n = (s - self.mean) / self.std
        a_n = (a - self.mean[6:14]) / self.std[6:14]
        
        # Image: HWC -> CHW, normalize (imgs is already HWC from storage)
        imgs_f = imgs.astype(np.float32) / 255.0
        # imgs shape is (seq_len, H, W, C) -> transpose to (seq_len, C, H, W)
        imgs_f = np.transpose(imgs_f, (0, 3, 1, 2))
        
        return (
            torch.tensor(s_n, dtype=torch.float32),
            torch.tensor(a_n, dtype=torch.float32),
            torch.tensor(imgs_f, dtype=torch.float32)
        )

def make_loaders(tr_seqs, va_seqs, batch_size):
    ds_tr = RoboDataset(tr_seqs, STATE_MEAN, STATE_STD)
    ds_va = RoboDataset(va_seqs, STATE_MEAN, STATE_STD)
    
    dl_tr = DataLoader(
        ds_tr, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=True
    )
    dl_va = DataLoader(
        ds_va, batch_size=batch_size, shuffle=False,
        num_workers=0
    )
    return dl_tr, dl_va

# Load Phase 1 data
log("--- Loading Phase 1 data ---")
train_p1 = torch.load(PREP_DIR / "train_seqs_s1.pt", weights_only=False)
val_p1 = torch.load(PREP_DIR / "val_seqs_s1.pt", weights_only=False)
log(f"Phase 1: {len(train_p1)} train, {len(val_p1)} val")

# Load Phase 2/3 data
log("--- Loading Phase 2/3 data ---")
train_p3 = torch.load(PREP_DIR / "train_seqs_s2.pt", weights_only=False)
val_p3 = torch.load(PREP_DIR / "val_seqs_s2.pt", weights_only=False)
log(f"Phase 2/3: {len(train_p3)} train, {len(val_p3)} val")

# Create dataloaders
log("--- Creating dataloaders ---")
p1_dl_tr, p1_dl_va = make_loaders(train_p1, val_p1, S1_BATCH)
p3_dl_tr, p3_dl_va = make_loaders(train_p3, val_p3, S3_BATCH)

# Test batch
s, a, i = next(iter(p1_dl_tr))
log(f"Phase 1 batch: states={s.shape}, actions={a.shape}, images={i.shape}")

s, a, i = next(iter(p3_dl_tr))
log(f"Phase 2/3 batch: states={s.shape}, actions={a.shape}, images={i.shape}")

# Check normalization
log("--- Normalization check ---")
s_mean = s.mean().item()
s_std = s.std().item()
log(f"State: mean={s_mean:.3f}, std={s_std:.3f}")
log(f"Action: mean={a.mean():.3f}, std={a.std():.3f}")
log(f"Image: mean={i.mean():.3f}, std={i.std():.3f}")

# Save info
info = {
    "timestamp": str(datetime.now()),
    "phase1_train": len(train_p1),
    "phase1_val": len(val_p1),
    "phase3_train": len(train_p3),
    "phase3_val": len(val_p3),
    "state_mean": s_mean,
    "state_std": s_std,
}
with open(RESULTS_DIR / "01_data.json", "w") as f:
    json.dump(info, f, indent=2)

log("")
log("=== DATA LOADING COMPLETE ===")
print("Results saved to results/01_data.txt")
print(f"Loaded: {len(train_p1)} train, {len(train_p3)} phase2/3 sequences")