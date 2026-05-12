# RoboChallenge Pipeline - Resume Plan
## Fresh Start After Fixes | May 6, 2026

---

## What Was Fixed

| Issue | Fix Applied |
|-------|-------------|
| **Spirit v1.5 not downloaded** | ✅ Downloaded to `spirit_base/` (~21 GB) |
| **Training script used state-only SimplePolicy** | ✅ Replaced with `train_lora_v2.py` using ImprovedPolicy |
| **Adapters too small (416 KB)** | ✅ Deleted all 18 old adapters - will re-train with proper size |
| **Hidden dim too small (256)** | ✅ Increased to 512 for better representation |

---

## Current State

| Metric | Before Fix | After Fix |
|--------|------------|-----------|
| **Adapters Trained** | 18 (too small) | 0 (will train proper size) |
| **Spirit Base Model** | ❌ Missing | ✅ Downloaded (~21 GB) |
| **Training Script** | train_lora.py (SimplePolicy) | train_lora_v2.py (ImprovedPolicy) |
| **Expected Adapter Size** | 416 KB (too small) | 1-5 MB (proper) |

---

## All 30 Tasks to Train

```
00. arrange_flowers
01. arrange_fruits
02. fold_the_clothes
03. hang_the_cup
04. hold_the_tray_with_both_hands
05. item_classification
06. lint_roller_remove_dirt
07. pack_the_items
08. pack_the_toothbrush_holder
09. paint_jam
10. pick_out_the_green_blocks
11. place_objects_into_desk_drawer
12. press_the_button
13. put_in_pen_container
14. put_the_books_back
15. put_the_pencil_case_into_the_schoolbag
16. put_the_shoes_back
17. scoop_with_a_small_spoon
18. shred_paper
19. stack_bowls
20. stamp_positioning
21. sweep_the_trash
22. tidy_up_the_makeup_table
23. tie_a_knot
24. turn_on_the_light_switch
25. untie_the_shoelaces
26. water_the_flowers
27. wipe_the_blackboard
28. wipe_the_table
29. wrap_with_a_soft_cloth
```

---

## Step-by-Step Instructions to Resume

### Step 1: Verify Setup

```bash
# Check Spirit base model exists
ls -la /teamspace/studios/this_studio/robot_world_model/spirit_base/

# Check training script exists
ls -la /teamspace/studios/this_studio/robot_world_model/src/train_lora_v2.py

# Check storage
df -h ~
```

Expected Spirit Base files:
- `model.safetensors` (~21 GB)
- `config.json`
- `README.md`

### Step 2: Start the Pipeline

```bash
cd /teamspace/studios/this_studio/robot_world_model
bash scripts/run_all_tasks.sh 2>&1 | tee logs/full_run.log &
```

The script will automatically:
1. Skip tasks that already have data (download → convert → train → delete raw)
2. Continue from where it left off
3. Save adapters to `lora_adapters/<task_name>/best_adapter.pt`

### Step 3: Monitor Progress

```bash
# Watch training progress
tail -f logs/full_run.log

# Check adapter count (should increase over time)
ls /teamspace/studios/this_studio/robot_world_model/lora_adapters/*/best_adapter.pt 2>/dev/null | wc -l

# Check adapter sizes (should be ~1-5 MB now)
du -h /teamspace/studios/this_studio/robot_world_model/lora_adapters/*/best_adapter.pt
```

### Step 4: Verify Adapter Sizes

**Expected:** 1-5 MB per adapter (not 416 KB)

If any adapter is still < 500 KB, there may be a training issue. Check logs.

### Step 5: After All 30 Complete

```bash
# Merge all adapters
python /teamspace/studios/this_studio/robot_world_model/scripts/merge_adapters.py

# Expected output: final_model/merged_model.pt (~50-100 MB)
ls -la /teamspace/studios/this_studio/robot_world_model/final_model/
```

---

## Key File Locations

```
/teamspace/studios/this_studio/robot_world_model/
├── spirit_base/                  # Spirit V1.5 base model (~21 GB)
│   ├── model.safetensors
│   └── config.json
├── lora_adapters/                 # Where trained adapters will go
│   └── <task_name>/
│       └── best_adapter.pt       # ~1-5 MB each
├── src/
│   ├── train_lora_v2.py          # NEW improved training script
│   └── world_model.py            # World model architecture
├── scripts/
│   ├── run_all_tasks.sh          # Main orchestrator (UPDATED)
│   ├── download_task.py          # Download task data
│   ├── convert_task.py           # Convert to training format
│   └── merge_adapters.py         # Merge all adapters
├── logs/                         # Training logs
└── final_model/                  # Final merged model output
```

---

## Environment Variables (if needed)

```bash
export HF_TOKEN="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"
```

---

## Estimated Time

- **Per task:** ~3-5 minutes (download + convert + train)
- **All 30 tasks:** ~2-3 hours
- **Merge:** ~1 minute

---

## If Something Goes Wrong

### Check logs first
```bash
# Look for errors in specific task logs
tail -50 logs/train_<task_name>.log
tail -50 logs/download_<task_name>.log
tail -50 logs/convert_<task_name>.log
```

### Common issues and fixes

| Issue | Fix |
|-------|-----|
| Download timeout | Re-run: `python scripts/download_task.py <task_name>` |
| Out of disk space | Check: `df -h ~` - need >20 GB free |
| Training fails | Check GPU: `nvidia-smi` |
| Adapter too small | Check training log for errors |

---

## Success Criteria

| Check | Target |
|-------|--------|
| Adapter count | 30 / 30 |
| Adapter size | 1-5 MB each |
| Total storage | < 150 GB |
| Final merged model | ~50-100 MB |

---

## Current Todo Status

- [x] Download Spirit v1.5 base model
- [x] Create improved training script (train_lora_v2.py)
- [x] Delete old small adapters
- [ ] Run all 30 tasks
- [ ] Verify adapter sizes
- [ ] Merge adapters
- [ ] Test inference

---

**To start now:** Run `bash /teamspace/studios/this_studio/robot_world_model/scripts/run_all_tasks.sh`