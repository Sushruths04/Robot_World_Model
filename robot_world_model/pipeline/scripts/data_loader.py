"""
Shared data loader for pipeline
"""
import sys
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from configs.config import (
    PREP_DIR,
    STATE_MEAN, STATE_STD,
)

class RoboDataset(Dataset):
    def __init__(self, seqs, mean, std):
        self.seqs = seqs
        self.mean = mean
        self.std = std
    
    def __len__(self):
        return len(self.seqs)
    
    def __getitem__(self, idx):
        s, a, imgs = self.seqs[idx]
        
        # Normalize states
        s_n = (s - self.mean) / self.std
        a_n = (a - self.mean[6:14]) / self.std[6:14]
        
        # Image: (seq, H, W, C) -> (seq, C, H, W)
        # First convert to float and normalize
        imgs_f = np.transpose(imgs.astype(np.float32) / 255.0, (0, 3, 1, 2))
        
        return (
            torch.tensor(s_n, dtype=torch.float32),
            torch.tensor(a_n, dtype=torch.float32),
            torch.tensor(imgs_f, dtype=torch.float32)
        )

def load_data(phase="phase1"):
    """Load train/val datasets"""
    if phase == "phase1":
        train_seqs = torch.load(PREP_DIR / "train_seqs_s1.pt", weights_only=False)
        val_seqs = torch.load(PREP_DIR / "val_seqs_s1.pt", weights_only=False)
    else:  # phase2/3
        train_seqs = torch.load(PREP_DIR / "train_seqs_s2.pt", weights_only=False)
        val_seqs = torch.load(PREP_DIR / "val_seqs_s2.pt", weights_only=False)
    
    return train_seqs, val_seqs

def get_dataloaders(batch_size=4, phase="phase3"):
    """Get train/val dataloaders"""
    train_seqs, val_seqs = load_data(phase)
    
    ds_train = RoboDataset(train_seqs, STATE_MEAN, STATE_STD)
    ds_val = RoboDataset(val_seqs, STATE_MEAN, STATE_STD)
    
    from torch.utils.data import DataLoader
    
    dl_tr = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=True
    )
    dl_va = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False,
        num_workers=0
    )
    
    return dl_tr, dl_va