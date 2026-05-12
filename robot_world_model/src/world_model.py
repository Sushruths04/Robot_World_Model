"""
World Model — GRU + VAE adapted for Table30v2 multi-task.
This is YOUR original contribution, not part of Spirit v1.5.
Used as:
  A) Auxiliary loss during VLA fine-tuning
  B) Test-time planning (simulate ahead, pick best action)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateEncoder(nn.Module):
    """Encode (image_feat + state) → latent z"""
    def __init__(self, img_dim=256, state_dim=14, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim + state_dim, 256),
            nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)

    def forward(self, img_feat, state):
        x = torch.cat([img_feat, state], dim=-1)
        h = self.net(x)
        return self.mu(h), self.logvar(h)


class WorldModelGRU(nn.Module):
    """
    Given current latent + action → predict next latent.
    Also predicts next state for auxiliary supervision.
    """
    def __init__(self, latent_dim=128, action_dim=8, hidden_dim=256,
                 state_dim=14, num_tasks=30, task_embed_dim=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.task_embed = nn.Embedding(num_tasks, task_embed_dim)

        input_dim = latent_dim + action_dim + task_embed_dim
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2,
                        batch_first=True, dropout=0.1)
        self.next_latent = nn.Linear(hidden_dim, latent_dim)
        self.next_state = nn.Linear(hidden_dim, state_dim)

    def forward(self, z, action, task_id, h=None):
        t_emb = self.task_embed(task_id)
        x = torch.cat([z, action, t_emb], dim=-1).unsqueeze(1)
        out, h_new = self.gru(x, h)
        out = out.squeeze(1)
        return self.next_latent(out), self.next_state(out), h_new


class MultiTaskWorldModel(nn.Module):
    """Full world model used as auxiliary loss during VLA fine-tuning."""

    def __init__(self, img_dim=256, state_dim=14, action_dim=8,
                 latent_dim=128, hidden_dim=256, num_tasks=30):
        super().__init__()
        self.encoder = StateEncoder(img_dim, state_dim, latent_dim)
        self.gru = WorldModelGRU(latent_dim, action_dim, hidden_dim,
                             state_dim, num_tasks)
        self.latent_dim = latent_dim

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, img_feat, state, action, next_state, task_id):
        mu, logvar = self.encoder(img_feat, state)
        z = self.reparameterize(mu, logvar)
        pred_next_z, pred_next_state, _ = self.gru(z, action, task_id)

        state_loss = F.mse_loss(pred_next_state, next_state)
        kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()

        return state_loss + 0.01 * kl_loss, pred_next_state

    @torch.no_grad()
    def predict_next_state(self, img_feat, state, action, task_id):
        mu, _ = self.encoder(img_feat, state)
        pred_next_z, pred_next_state, _ = self.gru(mu, action, task_id)
        return pred_next_state