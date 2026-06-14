#!/bin/bash
# =============================================================================
# ResNet18 DINO Benchmark Script — CIFAR-10
# =============================================================================
# Runs DINO self-supervised pretraining with ResNet18 backbone on CIFAR-10
# across 3 batch sizes (1024, 512, 256) for 100 epochs each.
#
# After each pretraining run:
#   1. KNN evaluation (k=10,20) for accuracy
#   2. Linear probe evaluation for classification accuracy
#
# Metrics tracked: start_loss, end_loss, accuracy (KNN + linear), GFLOPs, total_time
# Checkpoints saved every 20 epochs.
#
# Usage:
#   chmod +x run_cifar10_benchmark.sh
#   ./run_cifar10_benchmark.sh
# =============================================================================

# set -e  # Disabled: allow individual phases to fail without aborting the whole pipeline

# Get the directory where this script lives (so relative paths work from anywhere)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# ===================== CONFIGURATION =====================
DATA_PATH="/home/ub/NAS/datasets/cifar10_imagefolder"
TRAIN_DATA_PATH="${DATA_PATH}/train"
EPOCHS=100
WARMUP_EPOCHS=10
ARCH="resnet18"
BATCH_SIZES=(1024)
SAVECKP_FREQ=20
NUM_WORKERS=10
NPROC=1  # Number of GPUs

# Use GPU 1
export CUDA_VISIBLE_DEVICES=1

# CIFAR-10 has 10 classes
NUM_LABELS=10

# Linear probe settings
LINEAR_EPOCHS=100
LINEAR_LR=0.001
LINEAR_BATCH_SIZE=256

# Output base directory
OUTPUT_BASE="./output_resnet_cifar"

# Final results file
RESULTS_FILE="${OUTPUT_BASE}/benchmark_results.txt"

# Base port for torchrun — each invocation gets a unique port to avoid conflicts
BASE_PORT=29600
PORT_COUNTER=0

# =========================================================

# Function to get a unique port for each torchrun invocation
get_next_port() {
    local port=$((BASE_PORT + PORT_COUNTER))
    PORT_COUNTER=$((PORT_COUNTER + 1))
    echo "${port}"
}

# Function to clean up GPU memory between phases
cleanup_distributed() {
    echo "[Cleanup] Waiting for distributed processes to release resources..."
    sleep 5
    python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    echo "[Cleanup] Done."
}

# Function to find the best available checkpoint in a directory.
# Prefers checkpoint.pth; falls back to the latest numbered checkpoint
# (e.g., checkpoint0080.pth). Prints the path to stdout, or empty if none found.
find_best_checkpoint() {
    local dir="$1"
    if [ -f "${dir}/checkpoint.pth" ]; then
        echo "${dir}/checkpoint.pth"
        return 0
    fi
    # Look for numbered checkpoints (checkpoint0020.pth, checkpoint0040.pth, etc.)
    local latest
    latest=$(ls -1 "${dir}"/checkpoint[0-9]*.pth 2>/dev/null | sort | tail -n 1)
    if [ -n "${latest}" ]; then
        echo "[Fallback] checkpoint.pth not found, using numbered checkpoint: ${latest}" >&2
        echo "${latest}"
        return 0
    fi
    # Nothing found
    return 1
}

echo ""
echo "============================================================"
echo "  ResNet18 DINO Benchmark — CIFAR-10"
echo "============================================================"
echo "  Architecture:  ${ARCH}"
echo "  Dataset:       CIFAR-10 (10 classes, 50k train, 10k val)"
echo "  Epochs:        ${EPOCHS}"
echo "  Batch Sizes:   ${BATCH_SIZES[*]}"
echo "  Data Path:     ${DATA_PATH}"
echo "  GPU VRAM:      32GB"
echo "  Checkpoint Freq: every ${SAVECKP_FREQ} epochs"
echo "============================================================"
echo ""

# Create output base directory
mkdir -p "${OUTPUT_BASE}"

# Set PyTorch CUDA memory allocation config to reduce fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Initialize results file
echo "============================================================" > "${RESULTS_FILE}"
echo "  ResNet18 DINO Benchmark Results — CIFAR-10" >> "${RESULTS_FILE}"
echo "  Date: $(date)" >> "${RESULTS_FILE}"
echo "  Dataset: CIFAR-10 (10 classes)" >> "${RESULTS_FILE}"
echo "============================================================" >> "${RESULTS_FILE}"
echo "" >> "${RESULTS_FILE}"

# Check if val directory exists for evaluation
if [ ! -d "${DATA_PATH}/val" ] || [ -z "$(ls -A ${DATA_PATH}/val 2>/dev/null)" ]; then
    echo "[WARNING] ${DATA_PATH}/val not found or has no class subfolders!"
    echo "[WARNING] KNN and Linear Probe evaluations will be SKIPPED."
    SKIP_EVAL=true
else
    SKIP_EVAL=false
fi

# ===================== RUN BENCHMARKS =====================
for BS in "${BATCH_SIZES[@]}"; do
    OUTPUT_DIR="${OUTPUT_BASE}/bs${BS}"
    LINEAR_OUTPUT_DIR="${OUTPUT_DIR}/linear_eval"
    mkdir -p "${OUTPUT_DIR}"
    mkdir -p "${LINEAR_OUTPUT_DIR}"

    echo ""
    echo "============================================================"
    echo "  STARTING: Batch Size = ${BS} (CIFAR-10)"
    echo "  Output:   ${OUTPUT_DIR}"
    echo "  Time:     $(date)"
    echo "============================================================"
    echo ""

    # ---------- PHASE 1: DINO Pretraining ----------
    echo "[Phase 1/3] DINO Pretraining (BS=${BS}, Epochs=${EPOCHS})..."

    MASTER_PORT=$(get_next_port)
    echo "[Phase 1/3] Using master_port=${MASTER_PORT}"

    torchrun --nproc_per_node=${NPROC} --master_port=${MASTER_PORT} main_dino.py \
        --arch ${ARCH} \
        --epochs ${EPOCHS} \
        --warmup_epochs ${WARMUP_EPOCHS} \
        --batch_size_per_gpu ${BS} \
        --optimizer sgd \
        --use_bn_in_head true \
        --use_fp16 true \
        --momentum_teacher 0.9995 \
        --data_path "${TRAIN_DATA_PATH}" \
        --output_dir "${OUTPUT_DIR}" \
        --saveckp_freq ${SAVECKP_FREQ} \
        --num_workers ${NUM_WORKERS} \
        2>&1 | tee "${OUTPUT_DIR}/train_log.txt"
    PHASE1_EXIT=$?

    if [ ${PHASE1_EXIT} -ne 0 ]; then
        echo "[Phase 1/3] WARNING: Pretraining FAILED for BS=${BS} (exit code: ${PHASE1_EXIT})"
        echo "[Phase 1/3] Will still attempt evaluation with any available checkpoint..."
    else
        echo "[Phase 1/3] Pretraining COMPLETE for BS=${BS}"
    fi
    echo ""

    # Clean up GPU memory between phases
    cleanup_distributed

    # Record pretraining metrics
    echo "--- Batch Size: ${BS} ---" >> "${RESULTS_FILE}"
    if [ -f "${OUTPUT_DIR}/metrics_summary.json" ]; then
        echo "Pretraining Metrics:" >> "${RESULTS_FILE}"
        cat "${OUTPUT_DIR}/metrics_summary.json" >> "${RESULTS_FILE}"
        echo "" >> "${RESULTS_FILE}"
    elif [ ${PHASE1_EXIT} -ne 0 ]; then
        echo "Pretraining: FAILED (exit code: ${PHASE1_EXIT})" >> "${RESULTS_FILE}"
        echo "" >> "${RESULTS_FILE}"
    fi

    # ---------- PHASE 2 & 3: Evaluation ----------
    if [ "${SKIP_EVAL}" = false ]; then
        # Find the best available checkpoint (checkpoint.pth or latest numbered)
        BEST_CKPT=$(find_best_checkpoint "${OUTPUT_DIR}")
        if [ -z "${BEST_CKPT}" ]; then
            echo "[Phase 2/3] ERROR: No checkpoint found in ${OUTPUT_DIR}, skipping evaluation"
            echo "KNN Evaluation: SKIPPED (no checkpoint)" >> "${RESULTS_FILE}"
            echo "Linear Probe: SKIPPED (no checkpoint)" >> "${RESULTS_FILE}"
            echo "" >> "${RESULTS_FILE}"
            echo ""
            echo "============================================================"
            echo "  COMPLETED: Batch Size = ${BS} (CIFAR-10)"
            echo "  Time: $(date)"
            echo "============================================================"
            echo ""
            continue
        fi

        echo "[Eval] Using checkpoint: ${BEST_CKPT}"

        # ---------- PHASE 2: KNN Evaluation ----------
        echo "[Phase 2/3] KNN Evaluation (BS=${BS})..."

        MASTER_PORT=$(get_next_port)
        echo "[Phase 2/3] Using master_port=${MASTER_PORT}"

        torchrun --nproc_per_node=${NPROC} --master_port=${MASTER_PORT} eval_knn.py \
            --arch ${ARCH} \
            --pretrained_weights "${BEST_CKPT}" \
            --checkpoint_key teacher \
            --data_path "${DATA_PATH}" \
            --nb_knn 10 20 \
            --batch_size_per_gpu 256 \
            --num_workers ${NUM_WORKERS} \
            2>&1 | tee "${OUTPUT_DIR}/knn_eval_log.txt"
        PHASE2_EXIT=$?

        if [ ${PHASE2_EXIT} -ne 0 ]; then
            echo "[Phase 2/3] WARNING: KNN Evaluation FAILED for BS=${BS} (exit code: ${PHASE2_EXIT})"
            echo "KNN Evaluation: FAILED (exit code: ${PHASE2_EXIT})" >> "${RESULTS_FILE}"
        else
            echo "[Phase 2/3] KNN Evaluation COMPLETE for BS=${BS}"
            echo "KNN Evaluation:" >> "${RESULTS_FILE}"
            grep "NN classifier result" "${OUTPUT_DIR}/knn_eval_log.txt" >> "${RESULTS_FILE}" 2>/dev/null || echo "  (no KNN results found)" >> "${RESULTS_FILE}"
        fi
        echo "" >> "${RESULTS_FILE}"
        echo ""

        # Clean up GPU memory between phases
        cleanup_distributed

        # ---------- PHASE 3: Linear Probe Evaluation ----------
        echo "[Phase 3/3] Linear Probe Evaluation (BS=${BS})..."

        MASTER_PORT=$(get_next_port)
        echo "[Phase 3/3] Using master_port=${MASTER_PORT}"

        torchrun --nproc_per_node=${NPROC} --master_port=${MASTER_PORT} eval_linear.py \
            --arch ${ARCH} \
            --pretrained_weights "${BEST_CKPT}" \
            --checkpoint_key teacher \
            --data_path "${DATA_PATH}" \
            --output_dir "${LINEAR_OUTPUT_DIR}" \
            --epochs ${LINEAR_EPOCHS} \
            --lr ${LINEAR_LR} \
            --batch_size_per_gpu ${LINEAR_BATCH_SIZE} \
            --num_labels ${NUM_LABELS} \
            --num_workers ${NUM_WORKERS} \
            2>&1 | tee "${OUTPUT_DIR}/linear_eval_log.txt"
        PHASE3_EXIT=$?

        if [ ${PHASE3_EXIT} -ne 0 ]; then
            echo "[Phase 3/3] WARNING: Linear Probe FAILED for BS=${BS} (exit code: ${PHASE3_EXIT})"
            echo "Linear Probe Evaluation: FAILED (exit code: ${PHASE3_EXIT})" >> "${RESULTS_FILE}"
        else
            echo "[Phase 3/3] Linear Probe COMPLETE for BS=${BS}"
            echo "Linear Probe Evaluation:" >> "${RESULTS_FILE}"
            grep "Top-1 test accuracy" "${OUTPUT_DIR}/linear_eval_log.txt" >> "${RESULTS_FILE}" 2>/dev/null || echo "  (no linear results found)" >> "${RESULTS_FILE}"
            grep "Max accuracy so far" "${OUTPUT_DIR}/linear_eval_log.txt" | tail -1 >> "${RESULTS_FILE}" 2>/dev/null
        fi
        echo "" >> "${RESULTS_FILE}"
        echo ""

        # Clean up GPU memory before next batch size
        cleanup_distributed
    else
        echo "[Phase 2/3] KNN Evaluation SKIPPED (no val directory)"
        echo "[Phase 3/3] Linear Probe SKIPPED (no val directory)"
        echo "KNN Evaluation: SKIPPED (no val directory)" >> "${RESULTS_FILE}"
        echo "Linear Probe: SKIPPED (no val directory)" >> "${RESULTS_FILE}"
        echo "" >> "${RESULTS_FILE}"
    fi

    echo "============================================================"
    echo "  COMPLETED: Batch Size = ${BS} (CIFAR-10)"
    echo "  Time: $(date)"
    echo "============================================================"
    echo ""
done

# ===================== FINAL SUMMARY =====================
echo "" >> "${RESULTS_FILE}"
echo "============================================================" >> "${RESULTS_FILE}"
echo "  ALL RUNS COMPLETED at $(date)" >> "${RESULTS_FILE}"
echo "============================================================" >> "${RESULTS_FILE}"

echo ""
echo "============================================================"
echo "  ALL CIFAR-10 BENCHMARKS COMPLETED"
echo "============================================================"
echo ""
echo "Results saved to: ${RESULTS_FILE}"
echo ""
echo "Individual run outputs:"
for BS in "${BATCH_SIZES[@]}"; do
    echo "  BS=${BS}: ${OUTPUT_BASE}/bs${BS}/"
    echo "    - metrics_summary.json  (pretraining metrics)"
    echo "    - checkpoint.pth        (final checkpoint)"
    echo "    - train_log.txt         (full training log)"
    if [ "${SKIP_EVAL}" = false ]; then
        echo "    - knn_eval_log.txt      (KNN evaluation log)"
        echo "    - linear_eval_log.txt   (linear probe log)"
    fi
done
echo ""

# Print final summary table
echo "============================================================"
echo "  SUMMARY TABLE — CIFAR-10"
echo "============================================================"
printf "%-10s | %-12s | %-12s | %-10s | %-12s\n" "BatchSize" "Start Loss" "End Loss" "GFLOPs" "Total Time"
echo "--------------------------------------------------------------"
for BS in "${BATCH_SIZES[@]}"; do
    METRICS_FILE="${OUTPUT_BASE}/bs${BS}/metrics_summary.json"
    if [ -f "${METRICS_FILE}" ]; then
        START_LOSS=$(python3 -c "import json; d=json.load(open('${METRICS_FILE}')); print(f\"{d['start_loss']:.6f}\")" 2>/dev/null || echo "N/A")
        END_LOSS=$(python3 -c "import json; d=json.load(open('${METRICS_FILE}')); print(f\"{d['end_loss']:.6f}\")" 2>/dev/null || echo "N/A")
        GFLOPS=$(python3 -c "import json; d=json.load(open('${METRICS_FILE}')); print(f\"{d['gflops']:.4f}\")" 2>/dev/null || echo "N/A")
        TOTAL_TIME=$(python3 -c "import json; d=json.load(open('${METRICS_FILE}')); print(d['total_time_str'])" 2>/dev/null || echo "N/A")
        printf "%-10s | %-12s | %-12s | %-10s | %-12s\n" "${BS}" "${START_LOSS}" "${END_LOSS}" "${GFLOPS}" "${TOTAL_TIME}"
    else
        printf "%-10s | %-12s | %-12s | %-10s | %-12s\n" "${BS}" "N/A" "N/A" "N/A" "N/A"
    fi
done
echo "============================================================"