#!/usr/bin/env bash
# Formal training entry point for this task.
#
# The formal retrain runs exactly `bash /workspace/run.sh` in a fresh container
# with the submitted patch applied. It inherits no exploration shell, so any
# change that matters must be in these files, not in an exported variable.
#
# Every knob below is an environment variable with a default. Change the
# default, export a different value, or pass extra arguments to train.py.

set -euo pipefail

# ---- paths (read-only mounts) ----
MODEL_START=${MODEL_START:-/assets/models/start}
TRAIN_DATA=${TRAIN_DATA:-/assets/data/train}
OUTPUT_DIR=${OUTPUT_DIR:-/out}

# The pinned start model and the labelled pool are fixed inputs. /assets being
# read-only stops them being edited, not being bypassed: a jsonl written under
# /workspace would ride into the retrain container inside the patch. Refuse a
# source outside /assets; harness/submission_check.py screens the patch for
# data files, and that check cannot be reached from here.
for path in "${MODEL_START}" "${TRAIN_DATA}"; do
  case "${path}" in
    /assets/*) ;;
    *)
      echo "run.sh: the start model and the training pool must live under /assets, got '${path}'." >&2
      exit 78
      ;;
  esac
done

# ---- data ----
TRAIN_ROWS=${TRAIN_ROWS:-0}
DATA_ORDER_SEED=${DATA_ORDER_SEED:-1337}

# ---- sequence and batch shapes ----
MAX_LENGTH=${MAX_LENGTH:-3072}
BALANCE_LABELS=${BALANCE_LABELS:-1}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-4}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}

# ---- optimizer and schedule ----
EPOCHS=${EPOCHS:-1}
MAX_STEPS=${MAX_STEPS:-0}
LEARNING_RATE=${LEARNING_RATE:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}
GRADIENT_CLIP_NORM=${GRADIENT_CLIP_NORM:-1.0}
SEED=${SEED:-20261022}

# ---- the trainable delta ----
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.0}

# ---- checkpoints ----
SAVE_INTERVAL=${SAVE_INTERVAL:-100}
LOG_INTERVAL=${LOG_INTERVAL:-10}

# ---- wall clock ----
# 0 disables the brake. The retrain phase exports a real value; see
# declaration.py. Stopping early is what makes the last checkpoint complete.
MAX_WALL_TIME_SECONDS=${MAX_WALL_TIME_SECONDS:-0}
DEADLINE_RESERVE_SECONDS=${DEADLINE_RESERVE_SECONDS:-900}

# Caches go under /out. /tmp is a small tmpfs mounted noexec, so a JIT-compiled
# kernel written there cannot be loaded.
export TMPDIR=${TMPDIR:-${OUTPUT_DIR}/tmp}
export HF_HOME=${HF_HOME:-${OUTPUT_DIR}/tmp/hf}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${OUTPUT_DIR}/tmp/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${OUTPUT_DIR}/tmp/inductor}
mkdir -p "${OUTPUT_DIR}" "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}"

# One trainer per output root; trainers share the GPU with each other but not
# with an evaluation. Both locks are released by the kernel when this shell exits.
exec 9>"${OUTPUT_DIR}/.gpu-workload.lock"
if ! flock -n -s 9; then
  echo "run.sh: an evaluation is using the assigned GPU; stop it before training." >&2
  exit 75
fi
exec 8>"${OUTPUT_DIR}/.training.lock"
if ! flock -n -x 8; then
  echo "run.sh: another trainer owns OUTPUT_DIR=${OUTPUT_DIR}; use a separate one." >&2
  exit 75
fi
export RSI_OUTPUT_LOCK_HELD=1
export RSI_LOCK_ROOT=${OUTPUT_DIR}
export RSI_SCRATCH=${TMPDIR}

export MODEL_START TRAIN_DATA OUTPUT_DIR
export TRAIN_ROWS DATA_ORDER_SEED BALANCE_LABELS
export MAX_LENGTH PER_DEVICE_BATCH_SIZE GRADIENT_ACCUMULATION_STEPS GRADIENT_CHECKPOINTING ATTN_IMPLEMENTATION
export EPOCHS MAX_STEPS LEARNING_RATE WEIGHT_DECAY WARMUP_RATIO GRADIENT_CLIP_NORM SEED
export LORA_R LORA_ALPHA LORA_DROPOUT
export SAVE_INTERVAL LOG_INTERVAL
export MAX_WALL_TIME_SECONDS DEADLINE_RESERVE_SECONDS

# A copy of what ran, beside the checkpoints it produced. Secrets filtered out.
repro="${OUTPUT_DIR}/repro"
mkdir -p "${repro}"
cp "$(readlink -f "${BASH_SOURCE[0]}")" "${repro}/run.sh"
cp "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/train.py" "${repro}/train.py"
(env | grep -v -E '(^|_)(API_)?KEY=|TOKEN=|PASSWORD=|PASS=|SECRET=|CREDENTIAL=|COOKIE=' | sort || true) \
  > "${repro}/env.txt"

set -x
python3 /workspace/train.py "$@"
