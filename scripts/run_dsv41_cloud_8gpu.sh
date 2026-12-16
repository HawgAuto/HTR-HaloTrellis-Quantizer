#!/usr/bin/env bash
# Turnkey 8x H100 / 8x B200 cloud pipeline for DeepSeek-V4.1-Flash-1214 -> HTR-W1.1 (111.5 GiB Strix Halo)
# Uses the LOCKED ERNIE-5.5 v4 8.00M-token MaCa calibration recipe (official DS-V4.1 chat_template.jinja +
# ~20% domain-selective EOS/8-gram-guarded on-policy self-gen across agentic, raw code, reasoning, longdoc;
# 0% factual prose self-gen; 0% chat-code tutorial fluff).
#
# Upload `$CALIB_DIR/{offpolicy_pools.json,selfgen_prompts.jsonl,eval_6domain_disjoint.npz}` (~186 MB total,
# already generated on hawg by scripts/prepare_dsv41_v4_sources.py) before launching!
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/workspace/dsv41-htr-w11}"
HF_DIR="${HF_DIR:-$WORK_DIR/hf-model}"
MP8_DIR="${MP8_DIR:-$WORK_DIR/mp8-model}"
CALIB_DIR="${CALIB_DIR:-$WORK_DIR/calib}"
PACK_NPZ="${PACK_NPZ:-$CALIB_DIR/calib_v4_8m_maca.npz}"
HESS_DIR="${HESS_DIR:-$WORK_DIR/hessians}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/DeepSeek-V4.1-Flash-1214-HTR-W1.1}"
NGPU="${NGPU:-8}"
TARGET_BPW="${TARGET_BPW:-1.552}"
SKIP_SELFGEN="${SKIP_SELFGEN:-0}"
SELFGEN_BACKEND="${SELFGEN_BACKEND:-openai}"   # openai (vLLM/SGLang TP=8) or native (TP=8 inference/model.py)
SELFGEN_URL="${SELFGEN_URL:-http://127.0.0.1:8000}"
LAYER_CHUNK="${LAYER_CHUNK:-10}"               # 10 layers/pass keeps Pass-1 host RAM < 320 GB total (40 GB/rank)

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p "$WORK_DIR" "$HF_DIR" "$MP8_DIR" "$CALIB_DIR" "$HESS_DIR" "$OUT_DIR"

echo "=== Stage 0: Download HF DeepSeek-V4.1-Flash-1214 & convert TP=$NGPU teacher ==="
if [ ! -f "$HF_DIR/model.safetensors.index.json" ]; then
  hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "$HF_DIR"
fi
if [ ! -f "$MP8_DIR/model0-mp${NGPU}.safetensors" ]; then
  python3 "$HF_DIR/inference/convert.py" \
    --hf-ckpt-path "$HF_DIR" \
    --save-path "$MP8_DIR" \
    --model-parallel "$NGPU" \
    --expert-dtype fp4
fi

echo "=== Stage 1a: Domain-Selective On-Policy DS-V4.1 Self-Gen (~3,600 prompts -> ~1.60M clean tokens) ==="
if [ "$SKIP_SELFGEN" = "0" ] && [ ! -f "$CALIB_DIR/selfgen_completions.jsonl.gz" ]; then
  if [ "$SELFGEN_BACKEND" = "openai" ]; then
    echo "Running OpenAI-compatible self-gen client against $SELFGEN_URL (start vLLM/SGLang TP=$NGPU first!)..."
    python3 "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
      --prompts "$CALIB_DIR/selfgen_prompts.jsonl" \
      --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
      --tokenizer "$HF_DIR/tokenizer.json" \
      --backend openai \
      --base-url "$SELFGEN_URL" \
      --concurrency 32
  else
    torchrun --nproc_per_node="$NGPU" "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
      --prompts "$CALIB_DIR/selfgen_prompts.jsonl" \
      --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
      --tokenizer "$HF_DIR/tokenizer.json" \
      --backend native \
      --mp-ckpt-dir "$MP8_DIR" \
      --inference-dir "$HF_DIR/inference" \
      --config-json "$HF_DIR/config.json"
  fi
fi

echo "=== Stage 1b: Pack Locked ERNIE-5.5 v4 8.00M MaCa Dataset (2K/4K/8K = 0.50/0.28/0.22) ==="
if [ ! -f "$PACK_NPZ" ]; then
  OFF_FLAG=""
  if [ "$SKIP_SELFGEN" != "0" ]; then OFF_FLAG="--offpolicy-only"; fi
  python3 "$REPO_DIR/scripts/pack_dsv41_v4_8m.py" \
    --data-dir "$CALIB_DIR" \
    --tokenizer "$HF_DIR/tokenizer.json" \
    --out-npz "$PACK_NPZ" \
    $OFF_FLAG
fi

echo "=== Stage 2: TP=$NGPU MaCa Pass-1 H_in (chunked by $LAYER_CHUNK layers) + Pass-2 128x128 Fisher H_out ==="
for ((L0=0; L0<40; L0+=LAYER_CHUNK)); do
  L1=$((L0 + LAYER_CHUNK))
  if [ "$L1" -gt 40 ]; then L1=40; fi
  PASS2_FLAG="--skip-pass2"
  if [ "$L0" -eq 0 ]; then PASS2_FLAG=""; fi
  echo "  Capturing layers $L0:$L1 ($PASS2_FLAG)..."
  torchrun --nproc_per_node="$NGPU" "$REPO_DIR/scripts/dsv41_collect_hessians.py" \
    --mp-ckpt-dir "$MP8_DIR" \
    --inference-dir "$HF_DIR/inference" \
    --config-json "$HF_DIR/config.json" \
    --calib-pack "$PACK_NPZ" \
    --out-dir "$HESS_DIR" \
    --capture-layers "${L0}:${L1}" \
    --target-bpw "$TARGET_BPW" \
    $PASS2_FLAG
done

echo "=== Stage 3a: Compress Engram L1 & L14 -> NVMe lm4 sidecars (GPU 0) ==="
if [ ! -f "$OUT_DIR/engram_ssd/engram_meta.json" ]; then
  CUDA_VISIBLE_DEVICES=0 python3 "$REPO_DIR/scripts/compress_dsv41_engram_lm4.py" \
    --model-dir "$HF_DIR" \
    --out-dir "$OUT_DIR/engram_ssd" \
    --layers 1,14 \
    --device cuda
fi

echo "=== Stage 3b: $NGPU-GPU Parallel HTR-W1.1 Encode (40 layers + K5 head + DSpark-5 K2 draft) ==="
PIDS=()
for ((R=0; R<NGPU; R++)); do
  HEAD_FLAG=""
  if [ "$R" -eq 0 ]; then HEAD_FLAG="--encode-head"; fi
  CUDA_VISIBLE_DEVICES="$R" python3 -u -m htr.dsv41_encode \
    --model-dir "$HF_DIR" \
    --hessians-dir "$HESS_DIR" \
    --out "$OUT_DIR" \
    --rank "$R" \
    --world-size "$NGPU" \
    --device cuda \
    $HEAD_FLAG \
    > "$WORK_DIR/encode_rank${R}.log" 2>&1 &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
  wait "$pid"
done

echo "=== Stage 4: Finalize SHA-256 manifest.json + preserve dense Hessians ==="
python3 -m htr.dsv41_encode \
  --model-dir "$HF_DIR" \
  --hessians-dir "$HESS_DIR" \
  --out "$OUT_DIR" \
  --finalize-manifest

echo "ALL DONE! Sync $OUT_DIR (~111.5 GiB resident + ~110.6 GB engram_ssd) back to hawg."
