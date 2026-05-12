# Git Migration Guide - RoboChallenge Pipeline

**Date:** May 12, 2026  
**Purpose:** Transfer to new account and resume training faster

---

## What's Needed vs What's Downloadable

### MUST UPLOAD TO GIT (Cannot re-download)

| Item | Size | Location | Reason |
|------|------|----------|--------|
| **Spirit v1.5 Base Model** | 21 GB | `robot_world_model/spirit_base/` | HuggingFace requires auth token |
| **7 Trained Adapters** | 83 MB | `robot_world_model/lora_adapters/` | Already trained - saves ~1 hour |
| **Training Scripts** | 48 KB | `robot_world_model/src/` | Custom code, not on HF |
| **Pipeline Scripts** | 24 KB | `robot_world_model/scripts/` | Main orchestrator |
| **Config Files** | 16 KB | `robot_world_model/configs/` | Task list, norm stats |
| **Logs** | 3.5 MB | `robot_world_model/logs/` | Debug reference |
| **Documentation** | ~100 KB | All `*.md` files | Project docs |

### CAN DOWNLOAD FROM HUGGINGFACE (Don't upload)

| Item | Size | Notes |
|------|------|-------|
| Table30v2 dataset | ~40-60 GB total | Download per task during training |
| Spirit base (if needed) | 21 GB | Only if you don't upload your copy |

---

## Step-by-Step: What to Push to Git

### 1. First, check your git remote
```bash
git remote -v
```

### 2. Create a comprehensive .gitignore (if not exists)
Create file `robot_world_model/.gitignore`:
```
# Large files - upload manually
spirit_base/model.safetensors

# Raw task data - download from HF
task_data_tmp/
data/

# Checkpoints
checkpoints_v1/
checkpoints_v2/

# Generated files
*.pyc
__pycache__/
```

### 3. Add and commit everything except large files
```bash
cd /teamspace/studios/this_studio

# Add all code, configs, adapters, base model config
git add robot_world_model/src/
git add robot_world_model/scripts/
git add robot_world_model/configs/
git add robot_world_model/logs/
git add robot_world_model/lora_adapters/

# Add spirit_base config (NOT the 21GB model file)
git add robot_world_model/spirit_base/config.json
git add robot_world_model/spirit_base/README.md

# Add all markdown files
git add *.md

# Commit
git commit -m "RoboChallenge pipeline - 7/30 adapters trained, Spirit base ready"

# Push
git push origin main
```

### 4. Upload the 21GB Spirit base separately (Git LFS recommended)

**Option A: Git LFS (Recommended for 21GB)**
```bash
git lfs install
git lfs track "*.safetensors"
git add robot_world_model/spirit_base/model.safetensors
git commit -m "Add Spirit v1.5 base model (21GB)"
git push origin main
```

**Option B: Upload to HuggingFace Spaces (alternative)**
```bash
# Create a private HF dataset with Spirit base
huggingface-cli upload --repo-type dataset --repo-id YOUR_USERNAME/spirit-base-v1.5 robot_world_model/spirit_base/
```

**Option C: Upload to Google Drive/Dropbox (quick)**
Upload `spirit_base/` folder to GDrive, share link with yourself.

---

## On NEW Account: What to Do

### 1. Clone repo
```bash
git clone https://github.com/YOUR_USERNAME/robochallenge.git
cd robochallenge
```

### 2. Download Spirit base (if not using LFS)
```bash
# Option A: From HuggingFace (if you have HF token)
export HF_TOKEN="your_token_here"
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='your/spirit-repo', filename='model.safetensors', local_dir='robot_world_model/spirit_base/')"

# Option B: Download from your uploaded LFS/git
# Just git clone/pull will get the LFS files

# Option C: Re-download from scratch
pip install huggingface_hub
export HF_TOKEN="hf_YOUR_TOKEN"
python scripts/download_spirit_base.py
```

### 3. Resume training (will skip already done 7 adapters)
```bash
cd robot_world_model

# Set HuggingFace token
export HF_TOKEN="hf_YOUR_TOKEN"

# Start pipeline - will skip hang_the_cup, hold_the_tray_with_both_hands, etc.
bash scripts/run_all_tasks.sh
```

---

## What Gets Reused on New Account

| Item | From | Saves |
|------|------|-------|
| Spirit v1.5 base | Uploaded to git/LFS | 21 GB download |
| 7 trained adapters | Uploaded to git | ~30 min training |
| Training scripts | Uploaded to git | Setup time |
| Pipeline scripts | Uploaded to git | Setup time |
| Config files | Uploaded to git | Setup time |
| Table30v2 dataset | Download fresh | - |

**Time saved:** ~2-3 hours of download + training

---

## File Checklist for Git Push

```
robot_world_model/
├── spirit_base/              ✅ PUSH (config + README only, or full with LFS)
│   ├── model.safetensors      ⚠️  USE LFS or manual upload (21GB)
│   ├── config.json            ✅ PUSH
│   └── README.md              ✅ PUSH
├── lora_adapters/             ✅ PUSH (7 trained adapters, 83MB)
│   ├── hang_the_cup/
│   ├── hold_the_tray_with_both_hands/
│   ├── item_classification/
│   ├── lint_roller_remove_dirt/
│   ├── pack_the_items/
│   ├── pack_the_toothbrush_holder/
│   └── paint_jam/
├── src/                       ✅ PUSH (48KB)
│   ├── train_lora_v2.py
│   ├── train_lora.py
│   └── world_model.py
├── scripts/                   ✅ PUSH (24KB)
│   ├── run_all_tasks.sh
│   ├── download_task.py
│   └── convert_task.py
├── configs/                   ✅ PUSH (16KB)
│   ├── task_list.json
│   └── norm_stats.json
└── logs/                      ✅ PUSH (3.5MB)
    └── *.log

*.md files                     ✅ PUSH
```

**Total to push: ~22 GB (Spirit base + adapters + code)**

---

## Quick Commands Summary

### On OLD account (current):
```bash
# Install git lfs for large file support
git lfs install

# Track large model file
git lfs track "spirit_base/model.safetensors"

# Add everything
git add robot_world_model/

# But ignore raw data folders
git reset robot_world_model/task_data_tmp/
git reset robot_world_model/data/

# Commit and push
git commit -m "Pipeline with 7/30 adapters + Spirit v1.5"
git push origin main
```

### On NEW account:
```bash
git clone https://github.com/YOUR_USERNAME/robochallenge.git
cd robochallenge
git lfs install

# Pull large files
git lfs pull

# Download Table30v2 data
export HF_TOKEN="hf_YOUR_TOKEN"

# Resume training (skips already done 7)
bash robot_world_model/scripts/run_all_tasks.sh
```

---

## Storage on New Account

Minimum needed on new account:
- Spirit base: 21 GB
- 7 adapters: 83 MB
- Scripts/configs: ~100 KB
- Free space for remaining 23 tasks: ~50 GB

**Total: ~71 GB minimum**

---

## HuggingFace Token

Make sure to note your HF token - you'll need it on new account:
```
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
```
(or generate a new one at huggingface.co/settings/tokens)

---

**End of Migration Guide**