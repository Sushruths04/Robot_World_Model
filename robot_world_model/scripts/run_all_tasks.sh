#!/bin/bash
# scripts/run_all_tasks.sh
# THE MAIN SCRIPT — runs the full 30-task pipeline
# Usage: bash scripts/run_all_tasks.sh

set -e
cd /teamspace/studios/this_studio/robot_world_model

MAX_EPISODES=80
EPOCHS=5
BATCH_SIZE=32
LR=3e-4
CONVERTED_DIR="./data/converted"
ADAPTER_DIR="./lora_adapters"
LOG_DIR="./logs"
TASK_DATA_DIR="./task_data_tmp"
WM_PATH="./world_model/pretrained_wm.pt"

mkdir -p $CONVERTED_DIR $ADAPTER_DIR $LOG_DIR $TASK_DATA_DIR

source configs/task_list.json 2>/dev/null || true

TASK_LIST=$(python -c "import json; print('\n'.join(json.load(open('configs/task_list.json'))))")
TASK_ID=0

for TASK_NAME in $TASK_LIST; do
    echo ""
    echo "========================================================"
    echo "TASK ${TASK_ID}/30: ${TASK_NAME}"
    echo "========================================================"

    FREE_GB=$(df -BG ~ | tail -1 | awk '{print $4}' | sed 's/G//')
    if [ "$FREE_GB" -lt 20 ]; then
        echo "ERROR: Only ${FREE_GB}GB free. Aborting."
        exit 1
    fi
    echo "Free space: ${FREE_GB}GB"

    ADAPTER_PATH="${ADAPTER_DIR}/${TASK_NAME}"
    DATA_FILE="${CONVERTED_DIR}/${TASK_NAME}.jsonl"

    if [ -f "${ADAPTER_PATH}/best_adapter.pt" ]; then
        echo "  Already trained — skipping"
        TASK_ID=$((TASK_ID + 1))
        continue
    fi

    echo "  [1/4] Downloading data..."
    python scripts/download_task.py "$TASK_NAME" 2>&1 | tee "${LOG_DIR}/download_${TASK_NAME}.log"

    echo "  [2/4] Converting data..."
    python scripts/convert_task.py \
        --task "$TASK_NAME" \
        --task-id $TASK_ID \
        --raw-dir "${TASK_DATA_DIR}/${TASK_NAME}" \
        --output-dir "$CONVERTED_DIR" \
        --max-episodes $MAX_EPISODES \
        2>&1 | tee "${LOG_DIR}/convert_${TASK_NAME}.log"

    if [ ! -f "${DATA_FILE}" ]; then
        echo "  ERROR: Conversion failed, skipping task"
        TASK_ID=$((TASK_ID + 1))
        continue
    fi

    echo "  [3/4] Training LoRA adapter..."
    python src/train_lora_v2.py \
        --task "$TASK_NAME" \
        --task-id $TASK_ID \
        --data-file "${DATA_FILE}" \
        --wm-path "$WM_PATH" \
        --output-dir "$ADAPTER_PATH" \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --lr $LR \
        2>&1 | tee "${LOG_DIR}/train_${TASK_NAME}.log"

    echo "  [4/4] Cleaning up raw data..."
    rm -rf "${TASK_DATA_DIR}/${TASK_NAME}"
    rm -f "${DATA_FILE}"

    FREE_AFTER=$(df -BG ~ | tail -1 | awk '{print $4}' | sed 's/G//')
    echo "  Free space after cleanup: ${FREE_AFTER}GB"

    if [ -f "${ADAPTER_PATH}/world_model_updated.pt" ]; then
        cp "${ADAPTER_PATH}/world_model_updated.pt" "$WM_PATH"
        echo "  Updated world model checkpoint"
    fi

    echo "  Task ${TASK_NAME} complete."
    TASK_ID=$((TASK_ID + 1))
done

echo ""
echo "========================================================"
echo "ALL 30 TASKS COMPLETE"
echo "Total adapters: $(ls ${ADAPTER_DIR}/ | wc -l)"
echo "========================================================"