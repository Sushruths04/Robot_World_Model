"""
Step 03: Phase 2 - VAE Training
Train image encoder/decoder (variational autoencoder)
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
    CHECKPOINT_DIR, RESULTS_DIR, PREP_DIR,
    LATENT_DIM, STATE_MEAN, STATE_STD, SEED,
    P2_EPOCHS, P2_LR, P2_BETA, IMG_SIZE, GRAD_CLIP
)
from scripts.data_loader import load_data

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def log(msg):
    print(msg)
    with open(RESULTS_DIR / "03_phase2.txt", "a") as f:
        f.write(msg + "\n")

log(f"=== PHASE 2: VAE ===")
log(f"Timestamp: {datetime.now()}")
log(f"Device: {DEVICE}")
log("")

# VAE Encoder
class VAEEncoder(nn.Module):
    def __init__(self, ld=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU()
        )
        self.fc = nn.Sequential(nn.Linear(256*4*4, 256), nn.ReLU())
        self.mu = nn.Linear(256, ld)
        self.lv = nn.Linear(256, ld)
    
    def forward(self, x):
        h = self.fc(self.conv(x).flatten(1))
        mu = self.mu(h)
        lv = self.lv(h).clamp(-10, 10)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return mu, lv, z

# Image Decoder
class ImageDecoder(nn.Module):
    def __init__(self, ld=128):
        super().__init__()
        self.fc = nn.Linear(ld, 256*4*4)
        self.dc = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid()
        )
    
    def forward(self, z):
        return self.dc(self.fc(z).view(-1, 256, 4, 4).reshape(-1, 3, 64, 64))

# Load data
log("Loading data...")
train_p3, val_p3 = load_data("phase3")
dl_tr = DataLoader(train_p3, batch_size=4, shuffle=True, num_workers=0, drop_last=True)

log(f"Train: {len(train_p3)}")
log(f"Epochs: {P2_EPOCHS}, LR: {P2_LR}")
log("")

# Model
encoder = VAEEncoder(LATENT_DIM).to(DEVICE)
decoder = ImageDecoder(LATENT_DIM).to(DEVICE)
opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=P2_LR)

best_val = float('inf')

# Training
log("Training VAE...")
for epoch in range(1, P2_EPOCHS + 1):
    encoder.train()
    decoder.train()
    recon_losses = []
    kl_losses = []
    
    for _, _, imgs in dl_tr:
        imgs = imgs.to(DEVICE).float()  # Ensure float type
        B, K, C, H, W = imgs.shape
        flat = imgs.view(B * K, C, H, W)
        
        mu, lv, z = encoder(flat)
        recon = decoder(z)
        
        # Losses
        l_recon = F.mse_loss(recon, flat)
        l_kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).mean()
        loss = l_recon + P2_BETA * l_kl
        
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), GRAD_CLIP)
        opt.step()
        
        recon_losses.append(l_recon.item())
        kl_losses.append(l_kl.item())
    
    recon_mean = np.mean(recon_losses)
    kl_mean = np.mean(kl_losses)
    psnr = 10 * np.log10(1 / (recon_mean + 1e-10))
    
    total = recon_mean + P2_BETA * kl_mean
    if total < best_val:
        best_val = total
        torch.save({
            'encoder': encoder.state_dict(),
            'decoder': decoder.state_dict(),
        }, CHECKPOINT_DIR / "phase2_vae.pt")
        save_msg = " [BEST]"
    else:
        save_msg = ""
    
    log(f"Ep {epoch:2d}: recon={recon_mean:.5f}, KL={kl_mean:.3f}, PSNR={psnr:.1f}dB{save_msg}")

log("")
log(f"=== PHASE 2 COMPLETE ===")
log(f"Best: {best_val:.5f}")
log(f"Checkpoint: {CHECKPOINT_DIR / 'phase2_vae.pt'}")

# Save JSON
import json
results = {"phase": 2, "best_val": float(best_val), "psnr": float(psnr)}
with open(RESULTS_DIR / "03_phase2.json", "w") as f:
    json.dump(results, f, indent=2)

print("Results saved to results/03_phase2.txt")