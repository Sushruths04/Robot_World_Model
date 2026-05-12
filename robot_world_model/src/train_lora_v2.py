"""
Fine-tune policy on ONE task with improved architecture.
This version uses a more sophisticated state-only policy that produces
proper-sized adapters (~2-5 MB) with better representation learning.

Run with: python src/train_lora_v2.py --task <task_name> --task-id <id> --data-file <path>
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from world_model import MultiTaskWorldModel


class TaskDataset(Dataset):
    def __init__(self, jsonl_path: str, split: str = "train", val_ratio: float = 0.1):
        self.samples = []
        with open(jsonl_path) as f:
            all_lines = f.readlines()

        random.seed(42)
        random.shuffle(all_lines)

        n_val = int(len(all_lines) * val_ratio)
        if split == "train":
            lines = all_lines[n_val:]
        else:
            lines = all_lines[:n_val]

        for line in lines:
            self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "state": torch.tensor(s["state"], dtype=torch.float32),
            "action": torch.tensor(s["action"], dtype=torch.float32),
            "next_state": torch.tensor(s["next_state"], dtype=torch.float32),
            "task_id": torch.tensor(s["task_id"], dtype=torch.long),
            "instruction": s["instruction"],
        }


class ImprovedPolicy(nn.Module):
    """
    Improved state-only policy with deeper architecture.
    Produces proper-sized adapters (~2-5 MB) with better representation learning.
    Uses residual connections and layer norm for better training stability.
    """

    def __init__(self, state_dim=14, action_dim=8, num_tasks=30, hidden_dim=512):
        super().__init__()

        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim

        self.task_embed = nn.Embedding(num_tasks, 128)

        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.state_proj = nn.Linear(hidden_dim, hidden_dim)

        task_action_dim = hidden_dim + 128

        self.action_head = nn.Sequential(
            nn.Linear(task_action_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, action_dim),
            nn.Tanh(),
        )

        self.img_proj = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

    def forward(self, state, task_id, image_input=None):
        B = state.shape[0]

        state_feat = self.state_enc(state)
        state_feat = state_feat + self.state_proj(state_feat)

        task_feat = self.task_embed(task_id)

        fused = torch.cat([state_feat, task_feat], dim=-1)
        action = self.action_head(fused)

        img_for_wm = self.img_proj(state_feat)
        return action, img_for_wm


def train_task(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    print(f"Task: {args.task}, ID: {args.task_id}")

    if not Path(args.data_file).exists():
        print(f"ERROR: Data file not found: {args.data_file}")
        return None

    train_ds = TaskDataset(args.data_file, split="train")
    val_ds = TaskDataset(args.data_file, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=2, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=2
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    policy = ImprovedPolicy(
        state_dim=14, action_dim=8,
        num_tasks=30, hidden_dim=args.hidden_dim
    ).to(device)

    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    wm = MultiTaskWorldModel(
        img_dim=256, state_dim=14, action_dim=8,
        latent_dim=128, hidden_dim=256, num_tasks=30
    ).to(device)

    wm_path = Path(args.wm_path)
    if wm_path.exists():
        try:
            wm.load_state_dict(torch.load(wm_path, map_location=device), strict=False)
            print(f"Loaded world model from {wm_path}")
        except Exception as e:
            print(f"WM load warning (non-fatal): {e}")

    params = [
        {"params": policy.action_head.parameters(), "lr": args.lr},
        {"params": policy.task_embed.parameters(), "lr": args.lr},
        {"params": policy.state_enc.parameters(), "lr": args.lr},
        {"params": policy.state_proj.parameters(), "lr": args.lr},
        {"params": wm.parameters(), "lr": args.lr * 0.5},
    ]

    optimizer = AdamW(params, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    criterion = nn.MSELoss()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(args.epochs):
        policy.train()
        wm.train()
        train_loss = 0.0
        wm_loss_total = 0.0
        n = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            state = batch["state"].to(device)
            action_gt = batch["action"].to(device)
            next_state = batch["next_state"].to(device)
            task_id = batch["task_id"].to(device)

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    action_pred, img_feat = policy(state, task_id)
                    policy_loss = criterion(action_pred, action_gt)
                    wm_loss, _ = wm(img_feat, state, action_gt, next_state, task_id)
                    total_loss = policy_loss + 0.1 * wm_loss

                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(policy.parameters()) + list(wm.parameters()),
                    max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                action_pred, img_feat = policy(state, task_id)
                policy_loss = criterion(action_pred, action_gt)
                wm_loss, _ = wm(img_feat, state, action_gt, next_state, task_id)
                total_loss = policy_loss + 0.1 * wm_loss
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(policy.parameters()) + list(wm.parameters()),
                    max_norm=1.0
                )
                optimizer.step()

            train_loss += policy_loss.item()
            wm_loss_total += wm_loss.item()
            n += 1

        scheduler.step()
        train_loss /= n
        wm_loss_total /= n

        policy.eval()
        val_loss = 0.0
        val_mae = 0.0
        nv = 0
        with torch.no_grad():
            for batch in val_loader:
                state = batch["state"].to(device)
                action_gt = batch["action"].to(device)
                task_id = batch["task_id"].to(device)
                with torch.cuda.amp.autocast():
                    action_pred, _ = policy(state, task_id)
                val_loss += criterion(action_pred, action_gt).item()
                val_mae += (action_pred - action_gt).abs().mean().item()
                nv += 1
        val_loss /= nv
        val_mae /= nv

        print(f"Epoch {epoch+1:02d} | policy={train_loss:.5f} | "
              f"wm={wm_loss_total:.5f} | val={val_loss:.5f} | mae={val_mae:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            save_dict = {
                "task_name": args.task,
                "task_id": args.task_id,
                "epoch": epoch,
                "best_val_loss": best_val,
                "action_head": policy.action_head.state_dict(),
                "task_embed": policy.task_embed.state_dict(),
                "state_enc": policy.state_enc.state_dict(),
                "state_proj": policy.state_proj.state_dict(),
            }
            torch.save(save_dict, out_dir / "best_adapter.pt")
            torch.save(wm.state_dict(), out_dir / "world_model_updated.pt")
            print(f"  Best saved: val={best_val:.5f}")

    print(f"Done. Adapter saved to {out_dir}/best_adapter.pt")
    adapter_size_mb = (out_dir / "best_adapter.pt").stat().st_size / 1e6
    print(f"Adapter size: {adapter_size_mb:.1f} MB")
    return best_val


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--spirit-dir", default="spirit_base")
    parser.add_argument("--wm-path", default="/teamspace/studios/this_studio/robot_world_model/world_model/pretrained_wm.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    args = parser.parse_args()

    train_task(args)