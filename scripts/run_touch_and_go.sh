#!/usr/bin/env bash
set -euo pipefail

# One-click execution script for Touch-and-Go Strict V1 experiments
DATA_DIR="${1:-./data/Touch-and-Go}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "============================================================"
echo " AstroMod-RSI v2.0 | Touch-and-Go Strict V1 Full Experiment"
echo " Python : $PYTHON_BIN"
echo " Data   : $DATA_DIR"
echo " GPU    : CUDA_VISIBLE_DEVICES=$GPU_ID"
echo "============================================================"

# 1. Pre-flight check (~5s)
"$PYTHON_BIN" scripts/check_touch_and_go.py --data-dir "$DATA_DIR"

# 2. Extract T=6 multi-frame RGB + GelSight features (skipped if cache exists)
CACHE_FILE="$PROJECT_DIR/cache/touch_and_go_strict_v1_T6.pt"
if [ ! -f "$CACHE_FILE" ]; then
    "$PYTHON_BIN" scripts/extract_touch_and_go_features.py \
        --data-dir "$DATA_DIR" \
        --out-cache "$CACHE_FILE" \
        --backbone resnet18 \
        --img-size 128 \
        --batch-size 48 \
        --num-workers 6
else
    echo "[Skip] Feature cache already exists: $CACHE_FILE"
fi

# 3. Primary Experiment: Composite Dynamic Operational Shift (Visual + Tactile + Async)
"$PYTHON_BIN" scripts/run_experiments.py \
    --dataset touch_and_go \
    --cache "$CACHE_FILE" \
    --regime dynamic_shift \
    --seeds 42 1024 2026 \
    --rounds 8 \
    --source-epochs 28 \
    --inner-epochs 3 \
    --out-dir "$PROJECT_DIR/results/touch_and_go_dynamic_shift"

# 4. Secondary Experiment: Natural Cross-Session Real Shift (Zero Synthetic Perturbation)
"$PYTHON_BIN" scripts/run_experiments.py \
    --dataset touch_and_go \
    --cache "$CACHE_FILE" \
    --regime natural_shift \
    --seeds 42 1024 2026 \
    --rounds 8 \
    --source-epochs 28 \
    --inner-epochs 3 \
    --out-dir "$PROJECT_DIR/results/touch_and_go_natural_shift"

# 5. Single-Factor Perturbation Audits (Visual / Tactile / Async Shifts, 1-seed fast audit)
for REGIME in visual_shift tactile_shift async_shift; do
    "$PYTHON_BIN" scripts/run_experiments.py \
        --dataset touch_and_go \
        --cache "$CACHE_FILE" \
        --regime "$REGIME" \
        --seeds 42 \
        --rounds 8 \
        --source-epochs 28 \
        --inner-epochs 3 \
        --out-dir "$PROJECT_DIR/results/touch_and_go_${REGIME}"
done

# 6. Package lightweight results bundle (JSON + CSV + 300 DPI PNGs) for easy transfer
tar -czf "$PROJECT_DIR/server_results_bundle.tar.gz" \
    -C "$PROJECT_DIR" \
    results/touch_and_go_dynamic_shift \
    results/touch_and_go_natural_shift \
    results/touch_and_go_visual_shift \
    results/touch_and_go_tactile_shift \
    results/touch_and_go_async_shift

echo "============================================================"
echo " ALL DONE! Copy server_results_bundle.tar.gz (or metrics_summary.json)"
echo " back to your local workspace to auto-update the Word technical report."
echo "============================================================"
