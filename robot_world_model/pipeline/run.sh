#!/bin/bash
# Main Pipeline Runner
# Run from /teamspace/studios/this_studio/robot_world_model/pipeline

cd "$(dirname "$0")"

echo "========================================"
echo "V2 World Model Pipeline"
echo "========================================"

# Step 00: Setup
echo ""
echo ">>> Step 00: Environment Setup"
python scripts/00_setup.py
if [ $? -ne 0 ]; then
    echo "ERROR in step 00"
    exit 1
fi

# Step 01: Data
echo ""
echo ">>> Step 01: Load Data"
python scripts/01_data.py
if [ $? -ne 0 ]; then
    echo "ERROR in step 01"
    exit 1
fi

# Check if GPU is available, if not, warn but continue
if ! python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "WARNING: No GPU available. Training will be slow on CPU."
fi

# Step 02: Phase 1
echo ""
echo ">>> Step 02: Phase 1 (State GRU)"
python scripts/02_phase1.py
if [ $? -ne 0 ]; then
    echo "ERROR in step 02"
    exit 1
fi

# Step 03: Phase 2
echo ""
echo ">>> Step 03: Phase 2 (VAE)"
python scripts/03_phase2.py
if [ $? -ne 0 ]; then
    echo "ERROR in step 03"
    exit 1
fi

# Step 04: Phase 3
echo ""
echo ">>> Step 04: Phase 3 (World Model)"
python scripts/04_phase3.py
if [ $? -ne 0 ]; then
    echo "ERROR in step 04"
    exit 1
fi

echo ""
echo "========================================"
echo "Pipeline Complete!"
echo "========================================"
echo "Results in results/"
echo "Checkpoints in checkpoints/"