"""
VAE Models for Phase 2 and 3
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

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