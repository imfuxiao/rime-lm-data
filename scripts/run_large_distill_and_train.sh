#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

WORK_DIR="${WORK_DIR:-${REPO_ROOT}/work_large}"
VOCAB_DIR="${WORK_DIR}/vocab"
SHARD_DIR="${WORK_DIR}/shards_viterbi"
KD_DIR="${WORK_DIR}/qwen4_kd_viterbi"
CKPT_DIR="${WORK_DIR}/ckpt"
LOG_DIR="${WORK_DIR}/logs"
mkdir -p "${KD_DIR}" "${CKPT_DIR}" "${LOG_DIR}"

echo "[pipeline] Started under caffeinate at $(date)"

# ---------------------------------------------------------------------------
# Stage 0: Multi-Domain Corpus & 163,840 Viterbi Shards (auto-skipped if built)
# ---------------------------------------------------------------------------
if [[ ! -f "${WORK_DIR}/corpus/train.txt" ]]; then
  echo "[pipeline] Stage 0a: Building cleaned multi-domain Chinese corpus..."
  /usr/bin/caffeinate -ims uv run \
    --with pyarrow --with marisa-trie --with numpy \
    python "${REPO_ROOT}/train/build_large_v3_corpus.py" \
    --work-dir "${WORK_DIR}" > "${LOG_DIR}/step1_corpus_large.log" 2>&1
fi

if [[ ! -f "${SHARD_DIR}/train_tokens.bin" ]]; then
  echo "[pipeline] Stage 0b: Building 163,840 Marisa vocab, symmetric confusables & Viterbi shards..."
  /usr/bin/caffeinate -ims uv run \
    --with marisa-trie --with numpy \
    python "${REPO_ROOT}/train/prepare_large_v3_shards.py" \
    --work-dir "${WORK_DIR}" > "${LOG_DIR}/step2_shards_large.log" 2>&1
fi

# ---------------------------------------------------------------------------
# Stage A: 500,000-Sentence Qwen4-35B-A3B (4-bit MLX) Cross-Tokenizer Distillation
# ---------------------------------------------------------------------------
NEED_KD=1
if [[ -f "${KD_DIR}/kd_meta.json" ]]; then
  EXISTING_KD=$(python3 -c "import json; print(json.load(open('${KD_DIR}/kd_meta.json')).get('num_sents', 0))" 2>/dev/null || echo 0)
  if [[ "${EXISTING_KD}" -ge 480000 ]]; then
    echo "[pipeline] Found complete Qwen4 KD dataset (${EXISTING_KD} sents), skipping Stage A."
    NEED_KD=0
  fi
fi

if [[ "${NEED_KD}" -eq 1 ]]; then
  echo "[pipeline] Stage A: Running Qwen4-35B-A3B distillation for 500,000 multi-domain sentences..."
  /usr/bin/caffeinate -ims uv run \
    --with mlx-lm --with transformers --with requests --with marisa-trie --with numpy \
    python "${REPO_ROOT}/train/qwen4_distill.py" \
    --mode distill \
    --vocab-dir "${VOCAB_DIR}" \
    --shard-dir "${SHARD_DIR}" \
    --out-dir "${KD_DIR}" \
    --max-sents 500000 \
    --batch-size 24 \
    --pack-max-q 352 \
    --topk 48 \
    --min-tokens 5 \
    --max-tokens 40 \
    --seed 20261228 > "${LOG_DIR}/step4_qwen4_distill.log" 2>&1
  echo "[pipeline] Stage A DONE at $(date)"
fi

# ---------------------------------------------------------------------------
# Stage B: ~2.68B-Token 3-Phase RIMELM03-Large MLX Training (Pretrain + KD + STE INT8 QAT)
# ---------------------------------------------------------------------------
RESUME_ARGS=()
if [[ -f "${CKPT_DIR}/v3_pretrain.safetensors" && -f "${CKPT_DIR}/v3_pretrain.json" ]]; then
  DONE_STEPS=$(python3 -c "import json; print(json.load(open('${CKPT_DIR}/v3_pretrain.json')).get('completed_pretrain_steps', 0))" 2>/dev/null || echo 0)
  if [[ "${DONE_STEPS}" -gt 0 ]]; then
    echo "[pipeline] Auto-resuming Stage B from ${CKPT_DIR}/v3_pretrain.safetensors at step ${DONE_STEPS}..."
    RESUME_ARGS=(--resume "${CKPT_DIR}/v3_pretrain.safetensors" --resume-step "${DONE_STEPS}")
  fi
fi

echo "[pipeline] Stage B: Running ~2.68B-token RIMELM03-Large (215M, 10L, 8x1024 MoE, D_span=384) training..."
/usr/bin/caffeinate -ims uv run \
  --with mlx --with numpy --with safetensors \
  python "${REPO_ROOT}/train/train_v3_mlx.py" \
  --vocab-dir "${VOCAB_DIR}" \
  --work-dir "${WORK_DIR}" \
  --kd-dir "${KD_DIR}" \
  --ckpt-dir "${CKPT_DIR}" \
  --num-layers 10 \
  --tier1-layers 4 \
  --d-model 512 \
  --n-heads 8 \
  --n-kv-heads 2 \
  --embed-dim 256 \
  --ple-dim 128 \
  --d-ff-shared 1024 \
  --num-experts 8 \
  --d-ff-expert 1024 \
  --d-span 384 \
  --pretrain-epochs 3.0 \
  --kd-epochs 2 \
  --qat-steps 5000 \
  --batch-scale 1.25 \
  --lr 7.5e-4 \
  --exact-lse-interval 0 \
  "${RESUME_ARGS[@]}" >> "${LOG_DIR}/step5_train_large.log" 2>&1
echo "[pipeline] Stage B DONE at $(date)"

# ---------------------------------------------------------------------------
# Stage C: Export Pure-Neural ~208MB lm.bin + Offline Evaluation Report
# ---------------------------------------------------------------------------
echo "[pipeline] Stage C: Exporting pure-neural lm.bin..."
/usr/bin/caffeinate -ims uv run \
  --with mlx --with marisa-trie --with safetensors --with numpy \
  python "${REPO_ROOT}/train/export_lm3.py" \
  --ckpt "${CKPT_DIR}/v3_qat_final.safetensors" \
  --vocab-dir "${VOCAB_DIR}" \
  --work-dir "${WORK_DIR}" \
  --out-lm3 "${WORK_DIR}/lm.bin" > "${LOG_DIR}/step6_export_large.log" 2>&1

echo "[pipeline] ALL STAGES COMPLETE at $(date)!"
ls -lh "${WORK_DIR}/lm.bin"
