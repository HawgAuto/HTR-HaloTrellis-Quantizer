#!/usr/bin/env bash
# Split-pod / single-pod cloud runner for DeepSeek-V4.1-Flash-1214 -> HTR-W1.1 (111.5 GiB Strix Halo)
#
# Usage:
#   MODE=pod1 NGPU=4 bash scripts/run_dsv41_cloud_8gpu.sh   # Pod 1 (4x B300 or 8x H200): Download + Self-Gen + 8M Pack + H_in/H_out + Engram lm4
#   MODE=pod2 NGPU=2 LAYER_RANGE=0:40 ENCODE_HEAD=1 bash scripts/run_dsv41_cloud_8gpu.sh  # Pod 2 (cheap Blackwell/A100): HTR-W1.1 Encode + HF Push
#   MODE=all  NGPU=8 bash scripts/run_dsv41_cloud_8gpu.sh   # Single-shot 8x H200/B200
set -euo pipefail

MODE="${MODE:-all}"                            # pod1 | pod2 | all
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-/workspace/dsv41-htr-w11}"
HF_DIR="${HF_DIR:-$WORK_DIR/hf-model}"
MP_DIR="${MP_DIR:-/tmp/dsv41-mp-model}"        # Ephemeral local pod SSD so Network Volume stays lean!
CALIB_DIR="${CALIB_DIR:-$WORK_DIR/calib}"
PACK_NPZ="${PACK_NPZ:-$CALIB_DIR/calib_v4_8m_maca.npz}"
HESS_DIR="${HESS_DIR:-$WORK_DIR/hessians}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/DeepSeek-V4.1-Flash-1214-HTR-W1.1}"
NGPU="${NGPU:-4}"
TARGET_BPW="${TARGET_BPW:-1.552}"
SKIP_SELFGEN="${SKIP_SELFGEN:-0}"
SELFGEN_SERVER="${SELFGEN_SERVER:-sglang}"     # sglang | vllm | external | native
SELFGEN_PORT="${SELFGEN_PORT:-30000}"
LAYER_CHUNK="${LAYER_CHUNK:-10}"               # 10 layers/pass fits in GPU HBM3e on 4x B300 (121 GB/GPU) & 8x H200 (60 GB/GPU)!
LAYER_RANGE="${LAYER_RANGE:-0:40}"
ENCODE_HEAD="${ENCODE_HEAD:-1}"
HF_PUSH_REPO="${HF_PUSH_REPO:-}"               # e.g. hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p "$WORK_DIR" "$HF_DIR" "$MP_DIR" "$CALIB_DIR" "$HESS_DIR" "$OUT_DIR"

run_pod1() {
  echo "=== [POD 1] Stage 0: Download HF DeepSeek-V4.1-Flash-1214 -> $HF_DIR ==="
  if [ ! -f "$HF_DIR/model.safetensors.index.json" ] || [ ! -f "$HF_DIR/model-00048-of-00048.safetensors" ]; then
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "$HF_DIR"
  fi

  echo "=== [POD 1] Stage 1a: Domain-Selective On-Policy DS-V4.1 Self-Gen (3,600 prompts) ==="
  if [ "$SKIP_SELFGEN" = "0" ] && [ ! -f "$CALIB_DIR/selfgen_completions.jsonl.gz" ]; then
    if [ "$SELFGEN_SERVER" = "sglang" ] || [ "$SELFGEN_SERVER" = "vllm" ]; then
      SRV_PID=""
      cleanup_srv() {
        if [ -n "${SRV_PID:-}" ] && kill -0 "$SRV_PID" 2>/dev/null; then
          echo "Stopping $SELFGEN_SERVER (pid $SRV_PID)..."
          kill "$SRV_PID" || true
          wait "$SRV_PID" 2>/dev/null || true
          sleep 5
        fi
      }
      trap cleanup_srv EXIT

      if [ "$SELFGEN_SERVER" = "sglang" ]; then
        python3 -m sglang.launch_server \
          --model-path "$HF_DIR" \
          --tp-size "$NGPU" \
          --host 127.0.0.1 --port "$SELFGEN_PORT" \
          --mem-fraction-static 0.85 \
          > "$WORK_DIR/selfgen_server.log" 2>&1 &
        SRV_PID=$!
      else
        python3 -m vllm.entrypoints.openai.api_server \
          --model "$HF_DIR" \
          --tensor-parallel-size "$NGPU" \
          --host 127.0.0.1 --port "$SELFGEN_PORT" \
          --gpu-memory-utilization 0.88 \
          > "$WORK_DIR/selfgen_server.log" 2>&1 &
        SRV_PID=$!
      fi

      echo "Waiting for $SELFGEN_SERVER on http://127.0.0.1:$SELFGEN_PORT/v1/models ..."
      for _ in $(seq 1 180); do
        if ! kill -0 "$SRV_PID" 2>/dev/null; then
          echo "ERROR: $SELFGEN_SERVER exited early! Tail of log:" >&2
          tail -n 60 "$WORK_DIR/selfgen_server.log" >&2
          exit 1
        fi
        if curl -sf "http://127.0.0.1:$SELFGEN_PORT/v1/models" >/dev/null 2>&1; then
          echo "$SELFGEN_SERVER ready!"
          break
        fi
        sleep 5
      done

      python3 -u "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
        --prompts "$CALIB_DIR/selfgen_prompts.jsonl" \
        --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
        --tokenizer "$HF_DIR/tokenizer.json" \
        --backend openai \
        --base-url "http://127.0.0.1:$SELFGEN_PORT" \
        --model-name "$HF_DIR" \
        --concurrency 48

      cleanup_srv
      trap - EXIT
    elif [ "$SELFGEN_SERVER" = "external" ]; then
      python3 -u "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
        --prompts "$CALIB_DIR/selfgen_prompts.jsonl" \
        --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
        --tokenizer "$HF_DIR/tokenizer.json" \
        --backend openai \
        --base-url "http://127.0.0.1:$SELFGEN_PORT" \
        --model-name "$HF_DIR" \
        --concurrency 48
    else
      if [ ! -f "$MP_DIR/model0-mp${NGPU}.safetensors" ]; then
        python3 "$HF_DIR/inference/convert.py" --hf-ckpt-path "$HF_DIR" --save-path "$MP_DIR" --model-parallel "$NGPU" --expert-dtype fp4 --tokenizer-path "$HF_DIR"
      fi
      torchrun --nproc_per_node="$NGPU" "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
        --prompts "$CALIB_DIR/selfgen_prompts.jsonl" \
        --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
        --tokenizer "$HF_DIR/tokenizer.json" \
        --backend native \
        --mp-ckpt-dir "$MP_DIR" \
        --inference-dir "$HF_DIR/inference" \
        --config-json "$HF_DIR/config.json"
    fi
  fi

  echo "=== [POD 1] Stage 1b: Pack Locked ERNIE-5.5 v4 8.00M MaCa Dataset ==="
  if [ ! -f "$PACK_NPZ" ]; then
    OFF_FLAG=""
    if [ "$SKIP_SELFGEN" != "0" ]; then OFF_FLAG="--offpolicy-only"; fi
    python3 -u "$REPO_DIR/scripts/pack_dsv41_v4_8m.py" \
      --data-dir "$CALIB_DIR" \
      --tokenizer "$HF_DIR/tokenizer.json" \
      --out-npz "$PACK_NPZ" \
      $OFF_FLAG
  fi

  echo "=== [POD 1] Stage 2a: Convert TP=$NGPU teacher -> ephemeral $MP_DIR ==="
  if [ ! -f "$MP_DIR/model0-mp${NGPU}.safetensors" ]; then
    python3 "$HF_DIR/inference/convert.py" \
      --hf-ckpt-path "$HF_DIR" \
      --save-path "$MP_DIR" \
      --model-parallel "$NGPU" \
      --expert-dtype fp4 \
      --tokenizer-path "$HF_DIR"
  fi

  echo "=== [POD 1] Stage 2b: TP=$NGPU GPU-Resident MaCa Pass-1 H_in (chunk=$LAYER_CHUNK) + Pass-2 H_out ==="
  for ((L0=0; L0<40; L0+=LAYER_CHUNK)); do
    L1=$((L0 + LAYER_CHUNK))
    if [ "$L1" -gt 40 ]; then L1=40; fi
    # Skip chunk if all layers in chunk already have rank0 saved
    LAST_L=$(printf "%02d" $((L1 - 1)))
    if [ -f "$HESS_DIR/hessians_moe/layer_${LAST_L}_rank0.safetensors" ] && [ "$L0" -gt 0 ]; then
      echo "  Chunk $L0:$L1 already captured, skipping."
      continue
    fi
    PASS2_FLAG="--skip-pass2"
    if [ "$L0" -eq 0 ]; then PASS2_FLAG=""; fi
    echo "  Capturing layers $L0:$L1 ($PASS2_FLAG)..."
    torchrun --nproc_per_node="$NGPU" "$REPO_DIR/scripts/dsv41_collect_hessians.py" \
      --mp-ckpt-dir "$MP_DIR" \
      --inference-dir "$HF_DIR/inference" \
      --config-json "$HF_DIR/config.json" \
      --calib-pack "$PACK_NPZ" \
      --out-dir "$HESS_DIR" \
      --capture-layers "${L0}:${L1}" \
      --moe-hess-device auto \
      --target-bpw "$TARGET_BPW" \
      $PASS2_FLAG
  done
  rm -rf "$MP_DIR"

  echo "=== [POD 1] Stage 3a: Compress Engram L1 & L14 -> NVMe lm4 sidecars ==="
  if [ ! -f "$OUT_DIR/engram_ssd/engram_meta.json" ]; then
    CUDA_VISIBLE_DEVICES=0 python3 -u "$REPO_DIR/scripts/compress_dsv41_engram_lm4.py" \
      --model-dir "$HF_DIR" \
      --out-dir "$OUT_DIR/engram_ssd" \
      --layers 1,14 \
      --device cuda
  fi
  if [ -f "$OUT_DIR/engram_ssd/engram_meta.json" ]; then
    echo "  Engram lm4 verified -> removing raw Engram shards 47/48 (-200 GB freed on Network Volume)"
    rm -f "$HF_DIR/model-00047-of-00048.safetensors" "$HF_DIR/model-00048-of-00048.safetensors"
  fi
  echo "=== [POD 1] COMPLETE! Safe to terminate Pod 1 and launch cheap Pod 2 for Stage 3b encode! ==="
}

run_pod2() {
  echo "=== [POD 2] Stage 3b: $NGPU-GPU Parallel HTR-W1.1 Encode (layers $LAYER_RANGE) ==="
  L_START="${LAYER_RANGE%:*}"
  L_END="${LAYER_RANGE#*:}"
  TOTAL_L=$((L_END - L_START))
  PIDS=()
  for ((R=0; R<NGPU; R++)); do
    RL0=$((L_START + (R * TOTAL_L) / NGPU))
    RL1=$((L_START + ((R + 1) * TOTAL_L) / NGPU))
    HEAD_FLAG=""
    if [ "$R" -eq 0 ] && [ "$ENCODE_HEAD" = "1" ]; then HEAD_FLAG="--encode-head"; fi
    CUDA_VISIBLE_DEVICES="$R" python3 -u -m htr.dsv41_encode \
      --model-dir "$HF_DIR" \
      --hessians-dir "$HESS_DIR" \
      --out "$OUT_DIR" \
      --layer-range "${RL0}:${RL1}" \
      --device cuda \
      --delete-layer-hessians \
      $HEAD_FLAG \
      > "$WORK_DIR/encode_gpu${R}_${RL0}_${RL1}.log" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done

  if [ "$ENCODE_HEAD" = "1" ]; then
    echo "=== [POD 2] Stage 4: Finalize SHA-256 manifest.json ==="
    python3 -u -m htr.dsv41_encode \
      --model-dir "$HF_DIR" \
      --hessians-dir "$HESS_DIR" \
      --out "$OUT_DIR" \
      --finalize-manifest
    if [ -n "$HF_PUSH_REPO" ]; then
      echo "=== [POD 2] Pushing finished checkpoint -> private HF repo $HF_PUSH_REPO ==="
      hf repo create "$HF_PUSH_REPO" --private --exist-ok
      hf upload-large-folder "$HF_PUSH_REPO" "$OUT_DIR" --repo-type model --num-workers 8
    fi
  fi
  echo "=== [POD 2] COMPLETE! ==="
}

case "$MODE" in
  pod1) run_pod1 ;;
  pod2) run_pod2 ;;
  all)  run_pod1; run_pod2 ;;
  *) echo "Unknown MODE=$MODE (use pod1 | pod2 | all)" >&2; exit 1 ;;
esac
