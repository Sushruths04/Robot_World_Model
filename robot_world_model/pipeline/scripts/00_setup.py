"""
Step 00: Environment Setup
Check GPU, packages, disk space
"""
import sys
import subprocess
from pathlib import Path
import torch
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.config import RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(msg)
    with open(RESULTS_DIR / "00_setup.txt", "a") as f:
        f.write(msg + "\n")

log(f"=== SETUP CHECK ===")
log(f"Timestamp: {datetime.now()}")
log(f"")

# GPU check
log("--- GPU ---")
cuda = torch.cuda.is_available()
log(f"CUDA available: {cuda}")
if cuda:
    log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    log("No GPU - will use CPU (slower)")
log("")

# Storage check
log("--- Storage ---")
result = subprocess.run(["df", "-h", "/teamspace/studios/this_studio/"], capture_output=True, text=True)
log(result.stdout)
log("")

# PyTorch check
log("--- PyTorch ---")
log(f"Version: {torch.__version__}")
log("")

# Check data exists
log("--- Data ---")
PREP_DIR = Path("/teamspace/studios/this_studio/robot_world_model/preprocessed")
if PREP_DIR.exists():
    files = list(PREP_DIR.glob("*.pt"))
    log(f"Found {len(files)} preprocessed files:")
    for f in files:
        size_mb = f.stat().st_size / 1e6
        log(f"  {f.name}: {size_mb:.1f} MB")
else:
    log("WARNING: No preprocessed data found!")

log("")
log("=== SETUP COMPLETE ===")
print("Results saved to results/00_setup.txt")