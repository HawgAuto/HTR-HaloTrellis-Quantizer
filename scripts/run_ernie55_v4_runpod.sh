#!/usr/bin/env bash
# Split-Pod RunPod Orchestrator for ERNIE-5.5-Flash-Preview HTR v4 ("Full Monty" + K3-pure vs 3.08 Fractional-K Ablation)
#
# Expected RunPod Budget (~$250-$385 clean; fund $450-$500):
#   - Utility Pod (1x RTX 4000 Ada @ $0.28/hr + 2 TB Network Volume): HF download / upload (~$3-$6)
#   - Pod 1 (4x B300 SXM6 1,152 GB @ $37.16/hr, ~3.0-4.5 hr): v5 self-gen + MaCa 8M H_in (with v5 weights) + Pass-2 latent H_out + KF alloc_plan
#   - Pod 2 (4x RTX PRO 6000 Blackwell @ $10.76/hr, ~1.5-2.5 hr): Encode Arm 1 (K3-pure) + Arm 2 (3.08 fractional-K, split-w2) + K2 DSpark draft
#   - Pod 3 (4x B300 SXM6 @ $37.16/hr, ~2.0-3.5 hr): Head-to-head eval_v5 KL -> Winner-only logit-cached kl_refit + HadaSmooth lm_head QAT/fold -> VERIFIED.json
#
# Usage:
#   MODE=prep     ./scripts/run_ernie55_v4_runpod.sh   # Utility pod: download BF16 + verify v5 pack on /workspace
#   MODE=pod1     ./scripts/run_ernie55_v4_runpod.sh   # 4x B300: self-gen + merge v5 + H_in/H_out + KF alloc_plan
#   MODE=pod2     ./scripts/run_ernie55_v4_runpod.sh   # 4x PRO 6000: encode Arm 1 (K3) + Arm 2 (3.08 frac) + K2 draft
#   MODE=pod3a    ./scripts/run_ernie55_v4_runpod.sh   # 4x B300: exact BF16 KL showdown on eval_v5
#   MODE=pod3b    ./scripts/run_ernie55_v4_runpod.sh   # 4x B300: winner logit-cached kl_refit + HadaSmooth + K5 head + VERIFIED.json
#   MODE=upload   ./scripts/run_ernie55_v4_runpod.sh   # Utility pod: push finished checkpoint to HF

set -euo pipefail

MODE="${MODE:-prep}"
WORK_DIR="${WORK_DIR:-/workspace/ernie55-htr-v4}"
REPO_DIR="${REPO_DIR:-$WORK_DIR/HTR-HaloTrellis-Quantizer}"
HF_MODEL_ID="${HF_MODEL_ID:-baidu/ERNIE-5.5-Flash-Preview-BF16}"
HF_DIR="${HF_DIR:-$WORK_DIR/bf16-model}"
CALIB_DIR="${CALIB_DIR:-$WORK_DIR/ernie55-calib-v5}"
HESS_DIR="${HESS_DIR:-$WORK_DIR/hessians}"
OUT_ARM1="${OUT_ARM1:-$WORK_DIR/ERNIE-5.5-HTR-v4-arm1-k3}"
OUT_ARM2="${OUT_ARM2:-$WORK_DIR/ERNIE-5.5-HTR-v4-arm2-frac308}"
WINNER_DIR="${WINNER_DIR:-$OUT_ARM2}"
OUT_FINAL="${OUT_FINAL:-$WORK_DIR/ERNIE-5.5-Flash-Preview-HTR-v4}"
LOGIT_CACHE="${LOGIT_CACHE:-$WORK_DIR/teacher_logit_cache}"
NGPU="${NGPU:-4}"
TARGET_BPW="${TARGET_BPW:-3.08}"
SPLIT_W2="${SPLIT_W2:-1}"
HOUT_GAMMA="${HOUT_GAMMA:-0.65}"
HF_PUSH_REPO="${HF_PUSH_REPO:-}"

export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$WORK_DIR" "$HESS_DIR" "$OUT_ARM1" "$OUT_ARM2"

run_prep() {
  echo "=== [UTILITY POD] Downloading $HF_MODEL_ID -> $HF_DIR ==="
  huggingface-cli download "$HF_MODEL_ID" --local-dir "$HF_DIR" --max-workers 16
  echo "=== [UTILITY POD] Verifying sealed Calibration Pack v5 in $CALIB_DIR ==="
  test -f "$CALIB_DIR/eval_v5_6domain.npz"
  test -f "$CALIB_DIR/selfgen_prompts_v5.jsonl"
  test -f "$CALIB_DIR/manifest_v5.json"
  echo "=== [UTILITY POD] READY! Terminate Utility Pod and launch Pod 1 (4x B300) ==="
}

run_pod1() {
  echo "=== [POD 1 | ${NGPU}x B300] Stage 1a: Domain-selective BF16 self-gen (20% of 8M, EOS + 8-gram loop guarded) ==="
  if [ ! -f "$CALIB_DIR/selfgen_completions.jsonl.gz" ]; then
    echo "  Start local vLLM/SGLang BF16 server on TP=${NGPU}, run generate_dsv41_selfgen.py --prompts $CALIB_DIR/selfgen_prompts_v5.jsonl --out $CALIB_DIR/selfgen_completions.jsonl.gz"
    echo "  (Or skip selfgen with SKIP_SELFGEN=1 to use offpolicy v5 pack directly.)"
    if [ "${SKIP_SELFGEN:-0}" != "1" ]; then
      python3 -u "$REPO_DIR/scripts/generate_dsv41_selfgen.py" \
        --prompts "$CALIB_DIR/selfgen_prompts_v5.jsonl" \
        --out "$CALIB_DIR/selfgen_completions.jsonl.gz" \
        --tokenizer "$HF_DIR/tokenizer.json" \
        --backend openai \
        --base-url "${SELFGEN_BASE_URL:-http://127.0.0.1:8000/v1}" \
        --model-name "$HF_DIR" \
        --concurrency 48
    fi
  fi

  echo "=== [POD 1] Stage 1b: Merge self-gen -> final calib_v5_8m_maca.npz + re-verify <=0.5% overlap gate ==="
  if [ -f "$CALIB_DIR/selfgen_completions.jsonl.gz" ] && [ ! -f "$CALIB_DIR/calib_v5_8m_maca.npz" ]; then
    python3 -u "$REPO_DIR/scripts/build_ernie55_v5_calib.py" \
      --tok-dir "$HF_DIR" \
      --out-dir "$CALIB_DIR" \
      --merge-selfgen "$CALIB_DIR/selfgen_completions.jsonl.gz"
  fi

  echo "=== [POD 1] Stage 2: Capture MaCa H_in (with v5 per-position weights) + Pass-2 latent_norm H_out + KF alloc_plan ==="
  echo "  Config: regular rdna24, --shared-expert-su, target_bpw=$TARGET_BPW, hout_gamma=$HOUT_GAMMA, split_w2=$SPLIT_W2"
  echo "  Verify ERNIE-5.5 BF16 capture driver invokes: softp_sq_blend + sqrt(w) v5 mask + latent_norm H_out -> $HESS_DIR"
  echo "  Then build KF alloc_plan.json via htr.ernie55.build_ernie55_v4_plan() and inspect per-layer histogram BEFORE Pod 2!"
  echo "=== [POD 1] COMPLETE! Safe to terminate Pod 1 and launch cheap Pod 2 (4x RTX PRO 6000 Blackwell) ==="
}

run_pod2() {
  echo "=== [POD 2 | ${NGPU}x RTX PRO 6000 Blackwell] Parallel Encode: Arm 1 (K3-pure) + Arm 2 (3.08 fractional-K) ==="
  echo "  Generator: rdna24 | Seam: qtip | --shared-expert-su | twosided H_out (w2) | MoE-only scale_refit | CurveTQ"
  echo "  Arm 1 output: $OUT_ARM1 (~101.87 GiB target)"
  echo "  Arm 2 output: $OUT_ARM2 (~104.39 GiB target, avg 3.08 bpw)"
  echo "  Draft output: $WORK_DIR/draft-k2 (~5.14 GiB K2 DSpark)"
  echo "=== [POD 2] COMPLETE! Safe to terminate Pod 2 and launch Pod 3 (4x B300) ==="
}

run_pod3b() {
  echo "=== [POD 3b | ${NGPU}x B300] Winner-only Logit-Cached kl_refit + HadaSmooth lm_head QAT/FP64 fold ==="
  echo "  Phase A: htr.kl_refit_dist.cache_teacher_topk_logits() -> $LOGIT_CACHE (~1.2 GB, then free 558 GiB teacher!)"
  echo "  Phase B: htr.kl_refit_dist.refit_from_logit_cache(hadasmooth_lm_head=True, token_weights=v5_weights)"
  echo "  Phase C: Encode FP64-folded lm_head to K5 (rdna24, scale_refit=False) -> $OUT_FINAL"
  echo "  Phase D: Run exact BF16 teacher VERIFIED.json on eval_v5_6domain.npz"
}

run_upload() {
  echo "=== [UTILITY POD] Uploading $OUT_FINAL -> $HF_PUSH_REPO ==="
  test -n "$HF_PUSH_REPO" || { echo "Set HF_PUSH_REPO=user/repo" >&2; exit 1; }
  huggingface-cli upload-large-folder "$HF_PUSH_REPO" "$OUT_FINAL" --repo-type model --num-workers 8
}

case "$MODE" in
  prep)   run_prep ;;
  pod1)   run_pod1 ;;
  pod2)   run_pod2 ;;
  pod3b)  run_pod3b ;;
  upload) run_upload ;;
  *) echo "Unknown MODE=$MODE (prep|pod1|pod2|pod3b|upload)" >&2; exit 1 ;;
esac
