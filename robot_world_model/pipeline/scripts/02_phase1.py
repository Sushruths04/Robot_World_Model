"""
Step 02: Phase 1 - State GRU Training
Train state dynamics model (predict next state from current state + action)
"""
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.config import (
    CHECKPOINT_DIR, RESULTS_DIR,
    STATE_DIM, ACTION_DIM, S1_HIDDEN,
    S1_BATCH, S1_LR, S1_EPOCHS, S1_PATIENCE, GRAD_CLIP,
    STATE_MEAN, STATE_STD, SEED
)
from scripts.data_loader import load_data

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def log(msg):
    print(msg)
    with open(RESULTS_DIR / "02_phase1.txt", "a") as f:
        f.write(msg + "\n")

log(f"=== PHASE 1: STATE GRU ===")
log(f"Timestamp: {datetime.now()}")
log(f"Device: {DEVICE}")
log("")

# Model
class StateGRU(nn.Module):
    def __init__(self, sd=14, ad=8, hd=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(sd + ad, hd),
            nn.ReLU()
        )
        self.gru = nn.GRU(hd, hd, batch_first=True)
        self.out = nn.Linear(hd, sd)
    
    def forward(self, s, a):
        # s: (B, K, 14), a: (B, K-1, 8)
        x = torch.cat([s[:, :-1], a], dim=-1)  # (B, K-1, 22)
        x = F.relu(self.fc(x))
        out, _ = self.gru(x)
        return self.out(out)

# Load data
log("Loading data...")
train_p1, val_p1 = load_data("phase1")
dl_tr = DataLoader(train_p1, batch_size=S1_BATCH, shuffle=True, num_workers=0, drop_last=True)
dl_va = DataLoader(val_p1, batch_size=S1_BATCH, shuffle=False, num_workers=0)

log(f"Train: {len(train_p1)}, Val: {len(val_p1)}")
log(f"Epochs: {S1_EPOCHS}, LR: {S1_LR}")
log("")

# Model
model = StateGRU(STATE_DIM, ACTION_DIM, S1_HIDDEN).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=S1_LR)
sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

best_val = float('inf')
patience = 0

# Training loop
log("Training...")
for epoch in range(1, S1_EPOCHS + 1):
    # Train
    model.train()
    tr_losses = []
    for s_b, a_b, _ in dl_tr:
        s_b, a_b = s_b.to(DEVICE), a_b.to(DEVICE)
        
        pred = model(s_b, a_b)
        target = s_b[:, 1:]
        
        loss = F.mse_loss(pred, target)
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        
        tr_losses.append(loss.item())
    
    # Validate
    model.eval()
    va_losses = []
    with torch.no_grad():
        for s_b, a_b, _ in dl_va:
            s_b, a_b = s_b.to(DEVICE), a_b.to(DEVICE)
            pred = model(s_b, a_b)
            target = s_b[:, 1:]
            va_losses.append(F.mse_loss(pred, target).item())
    
    tr_mean = np.mean(tr_losses)
    va_mean = np.mean(va_losses)
    
    sch.step(va_mean)
    
    # Save best
    if va_mean < best_val:
        best_val = va_mean
        patience = 0
        torch.save(model.state_dict(), CHECKPOINT_DIR / "phase1_gru.pt")
        save_msg = " [BEST]"
    else:
        patience += 1
        save_msg = ""
    
    log(f"Ep {epoch:2d}: train={tr_mean:.5f}, val={va_mean:.5f}{save_msg}")
    
    if patience >= S1_PATIENCE:
        log(f"Early stop at epoch {epoch}")
        break

log("")

# Final evaluation
log("Final evaluation...")
model.load_state_dict(torch.load(CHECKPOINT_DIR / "phase1_gru.pt"))
model.eval()

all_pred, all_true = [], []
with torch.no_grad():
    for s_b, a_b, _ in dl_va:
        s_b, a_b = s_b.to(DEVICE), a_b.to(DEVICE)
        pred = model(s_b, a_b)
        all_pred.append(pred.cpu())
        all_true.append(s_b[:, 1:].cpu())

preds = torch.cat(all_pred, 0)
trues = torch.cat(all_true, 0)

# Denormalize for RMSE
preds_r = preds * STATE_STD + STATE_MEAN
trues_r = trues * STATE_STD + STATE_MEAN

rmse = ((preds_r - trues_r) ** 2).mean(dim=[0, 1]).sqrt()
dim_names = [f'j{i}' for i in range(6)] + [f'ee{i}' for i in range(7)] + ['grip']

log("Per-dim RMSE:")
for n, r in zip(dim_names, rmse):
    log(f"  {n:5s}: {r.item():.5f}")

ee_rmse = ((preds_r - trues_r)[:, :, 6:9]).norm(dim=-1).mean().item()
log(f"EE position error: {ee_rmse * 100:.2f} cm")

# Save results
results = {
    "phase": 1,
    "best_val_mse": float(best_val),
    "ee_error_cm": float(ee_rmse * 100),
    "epochs": epoch,
    "device": str(DEVICE),
}
import json
with open(RESULTS_DIR / "02_phase1.json", "w") as f:
    json.dump(results, f, indent=2)

log("")
log("=== PHASE 1 COMPLETE ===")
log(f"Best val MSE: {best_val:.5f}")
log(f"Checkpoint: {CHECKPOINT_DIR / 'phase1_gru.pt'}")
print(f"Results saved to results/02_phase1.txt")