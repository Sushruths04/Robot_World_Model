# ⚡ Lightning AI — Complete Setup, Connection & Persistence Guide
## RoboChallenge World Model | ARX5 | `turn_on_the_light_switch`

---

## 🆚 Lightning AI vs Google Colab — Why the Switch

| Feature | Google Colab (old) | Lightning AI (new) |
|---|---|---|
| **Session reset** | Everything wiped on disconnect | **Nothing ever resets** |
| **Packages** | Reinstall every session (~2 min) | Install once, stay forever |
| **Raw dataset** | Re-download every session (~10 min) | Download once, stays on disk |
| **Checkpoints** | Needed Drive sync code | Just save to local path |
| **GPU attach** | Runtime type setting | Click a button in UI |
| **GPU cost** | Hidden in Google limits | Clear $/hr pricing |
| **Free storage** | 15 GB Google Drive | **100 GB studio storage** |
| **Code editor** | Basic Colab UI | Full VS Code or JupyterLab |
| **SSH access** | ❌ No | ✅ Yes |
| **Resume time** | ~4 min (drive mount + reinstall) | **~30 sec (everything cached)** |

---

## 📋 Part 1 — Creating Your Account & First Studio

### Step 1: Sign Up
1. Go to **https://lightning.ai/sign-up**
2. Sign up with email (use `.edu` or company email for instant verification)
3. Verify your phone number → unlocks **15 free GPU credits** (~22 hours on T4)
4. Complete onboarding steps (they take 2 minutes)

### Step 2: Create a Studio
1. Click **"New Studio"** (top right of dashboard)
2. Give it a name: `robo-world-model`
3. Select **"Blank Studio"** template
4. Click **Create** — starts on CPU (free, no credits used)

### Step 3: Open Jupyter Notebook
1. In your studio, look at the right panel
2. Click **"+"** to add a plugin
3. Select **"Jupyter Notebook"**
4. JupyterLab opens in your browser — this is your notebook environment
5. Upload your `.ipynb` files by dragging them into the file browser (left panel)

### Step 4: Attach a GPU (only when training)
1. Top-right of your studio: find the **machine selector** (shows `CPU-4` by default)
2. Click it → select your GPU:

| GPU | VRAM | Cost/hr | Best for |
|---|---|---|---|
| **T4** | 16 GB | **$0.68/hr** | Our default — V1 and V2 |
| L4 | 24 GB | $0.70/hr | V2 with larger batch sizes |
| A10G | 24 GB | $1.80/hr | Faster training, premium |
| A100 | 40/80 GB | $3.50/hr | Overkill for this project |

3. The studio instantly switches to GPU — **your files are unchanged**
4. **Switch back to CPU** when not training to stop using credits

> ⚠️ **Cost awareness for this project:**
> - Phase 1 training (~15 min on T4): ~$0.17
> - Phase 2 VAE pretraining (~8 min): ~$0.09
> - Phase 3 full V2 (~60 min): ~$0.68
> - **Full V2 end-to-end: ~$1.00**
> - Full V1 end-to-end: ~$0.60
> - Evaluation/GIF (no GPU needed): $0.00

---

## 📁 Part 2 — Storage & Paths (The Most Important Section)

### The One Path You Need to Know

```
/teamspace/studios/this_studio/
```

This is your **persistent studio filesystem**. Everything here survives:
- GPU attach/detach
- Studio sleep/wake
- Session disconnects
- Browser close

It is equivalent to your laptop's home folder — it never resets.

### How Our Project Uses It

```
/teamspace/studios/this_studio/
└── robot_world_model/
    ├── raw_data/                       ← RAW DATASET HERE (16 GB, persistent!)
    │   └── turn_on_the_light_switch/   ← downloaded once, stays forever
    │
    ├── configs/
    │   ├── norm_stats.json             ← ~1 KB   CRITICAL
    │   ├── config_v1.json              ← ~2 KB
    │   └── config_v2.json              ← ~2 KB
    │
    ├── preprocessed/
    │   ├── train_seqs_s1.pt            ← ~50–200 MB
    │   ├── val_seqs_s1.pt              ← ~10–40 MB
    │   ├── train_seqs_s2.pt            ← ~25–100 MB
    │   └── val_seqs_s2.pt              ← ~5–20 MB
    │
    ├── checkpoints_v1/
    │   ├── stage1_best.pt              ← ~1-2 MB
    │   ├── encoder_pretrained.pt       ← ~12-15 MB
    │   └── world_model_best.pt         ← ~30-40 MB
    │
    └── checkpoints_v2/
        ├── phase1_gru.pt               ← ~1-2 MB
        ├── phase2_vae.pt               ← ~15-20 MB
        └── world_model_v2_best.pt      ← ~35-50 MB
```

### Storage Budget
| Item | Size | Persists? |
|---|---|---|
| Raw dataset (`turn_on_the_light_switch`) | ~16 GB | ✅ YES — download once ever |
| Preprocessed sequences (all) | ~100–360 MB | ✅ YES |
| All checkpoints (V1 + V2) | ~100–130 MB | ✅ YES |
| Configs + norm stats | ~5 KB | ✅ YES |
| **Total** | **~16.5 GB** | ✅ Fits in 100 GB free storage |

> **Key advantage over Colab:** The raw dataset is stored permanently. You never download 16 GB again. Sessions 2, 3, 4... start instantly.

### What Does NOT Persist (Important!)
```
/tmp/          ← temporary files, reset on machine change
/home/user/    ← home dir is ephemeral (NOT the teamspace)
pip cache      ← packages ARE persistent if installed to site-packages
```

---

## 🔌 Part 3 — Connection Methods

### Method A: Browser (default, easiest)
Just open `lightning.ai` and your studio is there. JupyterLab or VS Code in the browser.
No setup needed. This is what you're already using.

### Method B: Connect Local VS Code to Lightning AI Studio

This lets you use your local VS Code with Lightning AI's GPU. Best for debugging.

**Step 1:** In your Lightning AI studio (browser), click the **"..."** menu → **"SSH Access"**

**Step 2:** Copy the SSH command shown. It looks like:
```bash
ssh user@<studio-id>.lightning.ai -p 22
```

**Step 3:** In your local VS Code:
1. Install extension: `Remote - SSH` (ms-vscode-remote.remote-ssh)
2. Press `Ctrl+Shift+P` → type `Remote-SSH: Connect to Host`
3. Paste the SSH connection string from Step 2
4. VS Code connects to the Lightning AI studio
5. Open `/teamspace/studios/this_studio/robot_world_model/` as your workspace

**Step 4:** To use Jupyter in local VS Code:
1. Install extension: `Jupyter` (ms-toolsai.jupyter)
2. Open your `.ipynb` file
3. Click "Select Kernel" → "Python Environments" → the Lightning AI kernel

### Method C: Connect Local PyCharm
1. `File → Remote Development → SSH`
2. Add new SSH config with the Lightning AI credentials from the studio portal
3. PyCharm connects and syncs to the remote studio filesystem

### Method D: Run from local terminal via SSH
```bash
# SSH into studio
ssh user@<studio-id>.lightning.ai -p 22

# Navigate to workspace
cd /teamspace/studios/this_studio/robot_world_model/

# Run training directly
python train_v1.py
```

---

## 🔄 Part 4 — GPU Management (Save Credits)

### The CPU ↔ GPU Workflow

```
1. Open studio → CPU (free)
2. Write/edit code → CPU
3. Ready to train → Switch to T4 ($0.68/hr starts)
4. Run all training cells → GPU busy
5. Training done → Switch back to CPU ($0.00/hr)
6. Evaluate, plot, GIF generation → CPU (free)
7. Switch to GPU again only for Stage 2 training
```

### How to Switch GPU in Studio
- Top-right machine selector → choose GPU → instant switch, files unchanged
- To stop billing: switch back to CPU
- Studio can "sleep" (auto after inactivity) — files persist, GPU billing stops

### Auto-Sleep
Lightning AI auto-sleeps studios after inactivity. When you return:
- Files: all there
- Packages: all there
- Environment: exactly as you left it
- GPU: detached (good — saves credits)

---

## ⚡ Part 5 — Package Management (Lightning AI Advantage)

Unlike Colab, **packages installed with `pip install` persist across sessions**.

### First-Time Install
```bash
# Run once in a terminal — never again
pip install opencv-python-headless imageio imageio-ffmpeg
pip install 'huggingface_hub>=0.20' datasets
pip install einops tensorboard scikit-image matplotlib
pip install umap-learn   # for V2 latent visualization
```

After this, every notebook session already has these packages.

### System packages (ffmpeg)
```bash
sudo apt-get install -y ffmpeg libsm6 libxext6
```

> ⚠️ System apt packages (`ffmpeg`) do NOT persist between machine switches. The notebooks have a check cell that installs ffmpeg only if missing — it takes <10 seconds.

### Verify packages are present
```python
import cv2, imageio, torch
print(f"cv2: {cv2.__version__}, torch: {torch.__version__}")
```

---

## 🚀 Part 6 — Resume Entry Points

Since everything persists, the resume process is much simpler than Colab:

### Scenario 1: Fresh session (GPU just attached)
```
§0  Sanity check (GPU check)        ← 10 sec
§1  Check + install packages        ← 30 sec (skips if already installed)
§1b Imports                         ← 5 sec
§2  Set paths (no mounting!)        ← 2 sec
§4  Load config + norm_stats        ← 2 sec
§4b Load sequences from disk        ← 20 sec
    → Jump to your stage
```
**Total: ~1 minute to resume** (vs 4 min on Colab)

### Scenario 2: Continue V1 Stage 2 training
1. §0 → §1b → §2 → §4 → §4b (loads seqs)
2. §5 RESUME cell (loads `stage1_best.pt` — 2 sec)
3. §7 RESUME cell (loads `encoder_pretrained.pt` — 2 sec)
4. §8 training → runs

### Scenario 3: Continue V2 Phase 3
1. §0 → §1b → §2 → §4 → §4b (loads seqs)
2. §5 RESUME (loads `phase1_gru.pt`)
3. §7 RESUME (loads `phase2_vae.pt`)
4. §8 Phase 3 → runs

### Scenario 4: Eval / GIF only (no GPU needed!)
1. Switch to CPU (free) in studio
2. §0 → §1b → §2 → §4 → §4b
3. §5/§7/§8 RESUME cells (load checkpoints)
4. §9 evaluation — runs on CPU

---

## 🧰 Part 7 — Useful Terminal Commands Inside Studio

```bash
# Check available disk space
df -h /teamspace/studios/this_studio/

# Check GPU
nvidia-smi

# Check what's in your project folder
ls -lh /teamspace/studios/this_studio/robot_world_model/

# Check checkpoint sizes
du -sh /teamspace/studios/this_studio/robot_world_model/checkpoints_v1/*

# Monitor training GPU usage live
watch -n2 nvidia-smi

# Check if raw data is downloaded
ls /teamspace/studios/this_studio/robot_world_model/raw_data/

# Kill a stuck training process
kill -9 $(lsof /dev/nvidia0 | grep python | awk '{print $2}' | head -1)
```

---

## ⚠️ Part 8 — Common Mistakes on Lightning AI

| Mistake | Consequence | Fix |
|---|---|---|
| Saving files to `/tmp/` | Lost on machine switch | Always save to `/teamspace/studios/this_studio/` |
| Saving files to `/home/user/` | May not persist | Use teamspace path |
| Running training on CPU | Very slow (100× slower) | Switch to GPU first |
| Leaving GPU attached after training | Burns credits | Switch back to CPU immediately |
| Running `!apt-get install ffmpeg` in every cell | Slows startup | Use the check cell (runs only if not installed) |
| Running `pip install` with `--quiet` always | Hard to debug errors | Remove `--quiet` if something breaks |
| Changing `img_size` or `state_dim` mid-project | Shape mismatch on model load | Config saved to disk — reload it, don't retype |

---

## 💰 Part 9 — Credit Usage Calculator

Free plan gives **15 credits/month**. T4 costs approximately **$0.68/hr** ≈ **0.68 credits/hr**.

| Task | GPU | Time | Credits |
|---|---|---|---|
| Data download + preprocessing | CPU | ~15 min | **FREE** |
| V1 Stage 1 (State GRU) | T4 | 15 min | ~0.17 |
| V1 Encoder pretraining | T4 | 8 min | ~0.09 |
| V1 Stage 2 (Full WM) | T4 | 40 min | ~0.46 |
| V2 Phase 1 | T4 | 15 min | ~0.17 |
| V2 Phase 2 (VAE) | T4 | 8 min | ~0.09 |
| V2 Phase 3 (Full stochastic) | T4 | 60 min | ~0.68 |
| Evaluation + GIF | CPU | any | **FREE** |
| **Complete V1 + V2 first run** | T4 | ~2.5 hr | **~1.66** |
| **Resume + continue training (1 phase)** | T4 | ~1 hr | **~0.68** |

> With 15 free credits/month you can do ~9 full training sessions of 1 phase each, or 8 complete V2 runs.

---

## 📝 Session Start Checklist (30-second version)

```
□ lightning.ai → open studio
□ Machine selector → attach T4 (only if training)
□ Open notebook in JupyterLab
□ Run §0 (GPU check)
□ Run §1 (check packages — fast if already installed)
□ Run §1b (imports)
□ Run §2 (set paths — 2 seconds, no mounting)
□ Run §4 (load config from disk)
□ Run §4b (load sequences from disk — 20 sec)
□ Run RESUME cells for any checkpoints you need
□ Jump directly to your target training stage
```

---

*V1 notebook: `RoboChallenge_WorldModel_V1_LightningAI.ipynb`*
*V2 notebook: `RoboChallenge_WorldModel_V2_LightningAI.ipynb`*
*Platform: lightning.ai | Storage: `/teamspace/studios/this_studio/`*
