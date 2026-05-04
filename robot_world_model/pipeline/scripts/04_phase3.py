"""
Step 04: Phase 3 - Full World Model Training
Train the stochastic world model with image embeddings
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
    STATE_DIM, ACTION_DIM, LATENT_DIM, S2_HIDDEN,
    S3_BATCH, S3_LR, S3_EPOCHS, S3_PATIENCE, ROLLOUT_H, GRAD_CLIP, SEED,
    STATE_MEAN, STATE_STD
)
from scripts.data_loader import get_dataloaders
from scripts.phase2_models import VAEEncoder, ImageDecoder

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def log(msg):
    print(msg)
    with open(RESULTS_DIR / "04_phase3.txt", "a") as f:
        f.write(msg + "\n")

log(f"=== PHASE 3: WORLD MODEL ===")
log(f"Timestamp: {datetime.now()}")
log(f"Device: {DEVICE}")
log(f"Rollout horizon: {ROLLOUT_H}")
log("")

# Full World Model
class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = VAEEncoder(LATENT_DIM)
        self.sa_fc = nn.Sequential(nn.Linear(STATE_DIM + ACTION_DIM, 128), nn.ReLU())
        self.gru = nn.GRU(LATENT_DIM + 128, S2_HIDDEN, batch_first=True)
        self.state_pred = nn.Linear(S2_HIDDEN, STATE_DIM)
    
    def forward(self, imgs, states, actions, H=3, det=False):
        B, K, C, H_img, W_img = imgs.shape
        flat = imgs.reshape(B * K, C, H_img, W_img)
        
        mu, lv, z = self.encoder(flat)
        if det:
            z = mu
        z = z.view(B, K, -1)[:, 0]
        
        preds = []
        h = None
        for t in range(H):
            a_t = actions[:, t]
            s_t = states[:, t]
            
            sa = self.sa_fc(torch.cat([s_t, a_t], dim=-1))
            z_sa = torch.cat([z, sa], dim=-1).unsqueeze(1)
            out, h = self.gru(z_sa, h)
            s_pred = self.state_pred(out.squeeze(1))
            preds.append(s_pred)
        
        return torch.stack(preds, 1)

# Load data
log("Loading data...")
dl_tr, dl_va = get_dataloaders(S3_BATCH, "phase3")
log(f"Train: {len(dl_tr.dataset)}, Val: {len(dl_va.dataset)}")

# Model
model = WorldModel().to(DEVICE)

# Load VAE pretrained weights
vae_ckpt = torch.load(CHECKPOINT_DIR / "phase2_vae.pt", map_location=DEVICE)
model.encoder.load_state_dict(vae_ckpt['encoder'])
log("Loaded VAE pretrained weights")

opt = torch.optim.Adam(model.parameters(), lr=S3_LR, weight_decay=1e-5)

best_val = float('inf')
patience = 0

# Training
log("Training...")
for epoch in range(1, S3_EPOCHS + 1):
    model.train()
    tr_losses = []
    
    for s_b, a_b, i_b in dl_tr:
        s_b, a_b, i_b = s_b.to(DEVICE), a_b.to(DEVICE), i_b.to(DEVICE)
        
        preds = model(i_b, s_b, a_b, H=ROLLOUT_H)
        target = s_b[:, 1:1 + ROLLOUT_H]
        
        loss = F.mse_loss(preds, target)
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        
        tr_losses.append(loss.item())
    
    # Validate
    model.eval()
    va_losses = []
    with torch.no_grad():
        for s_b, a_b, i_b in dl_va:
            s_b, a_b, i_b = s_b.to(DEVICE), a_b.to(DEVICE), i_b.to(DEVICE)
            preds = model(i_b, s_b, a_b, H=ROLLOUT_H, det=True)
            target = s_b[:, 1:1 + ROLLOUT_H]
            va_losses.append(F.mse_loss(preds, target).item())
    
    tr_mean = np.mean(tr_losses)
    va_mean = np.mean(va_losses)
    
    if va_mean < best_val:
        best_val = va_mean
        patience = 0
        torch.save(model.state_dict(), CHECKPOINT_DIR / "world_model_v2_best.pt")
        save_msg = " [BEST]"
    else:
        patience += 1
        save_msg = ""
    
    log(f"Ep {epoch:2d}: train={tr_mean:.5f}, val={va_mean:.5f}{save_msg}")
    
    if patience >= S3_PATIENCE:
        log(f"Early stop at epoch {epoch}")
        break

# Results
model.load_state_dict(torch.load(CHECKPOINT_DIR / "world_model_v2_best.pt"))
model.eval()

all_preds, all_true = [], []
with torch.no_grad():
    for s_b, a_b, i_b in dl_va:
        s_b, a_b = s_b.to(DEVICE), a_b.to(DEVICE)
        preds = model(i_b, s_b, a_b, H=ROLLOUT_H, det=True)
        all_preds.append(preds.cpu())
        all_true.append(s_b[:, 1:1 + ROLLOUT_H].cpu())

preds = torch.cat(all_preds, 0)
trues = torch.cat(all_true, 0)

mse = F.mse_loss(preds, trues).item()
preds_r = preds * STATE_STD + STATE_MEAN
trues_r = trues * STATE_STD + STATE_MEAN
rmse = ((preds_r - trues_r) ** 2).mean().sqrt().item()

log(f"")
log(f"Final MSE: {mse:.5f}")
log(f"Final RMSE: {rmse:.4f}")

# Save JSON
import json
results = {
    "phase": 3,
    "best_val_mse": float(best_val),
    "rmse": float(rmse),
    "epochs": epoch,
    "rollout_H": ROLLOUT_H,
}
with open(RESULTS_DIR / "04_phase3.json", "w") as f:
    json.dump(results, f, indent=2)

log(f"")
log("=== PHASE 3 COMPLETE ===")
log(f"Best val MSE: {best_val:.5f}")
print(f"Results saved to results/04_phase3.txt")