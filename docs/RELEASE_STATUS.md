# HTR component status

## v0.5.0 (Current): HTR-W1.1 fractional-K, Ungerboeck `rdna24u`, and 8-GPU DeepSeek-V4.1 pipeline

- **HTR-W1.1 fractional-K wire & CUDA/HIP cooperative Viterbi (`htr/wire.py`, `htr/vit_v2.py`):** Supports `k4 ∈ {4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32}` (`K1.00`–`K5.00`) via periodic 4-step `K4_SCHED` shift schedules and variable-K MoE pools (`pack_moe_pool`, `dequant_moe_expert`). Measured `gfx1151` QTIP-seam Gaussian SQNR: `K1.00=5.64`, `K1.50=8.64`, `K2.00=11.59`, `K2.50=14.53`, `K3.00=17.43` dB. Integer `K2`–`K5` streams remain 100% bit-identical to `HTR-W1`.
- **Ungerboeck-tuned `rdna24u` generator (`htr/wire.py`, `htr/encode.py`, `htr/twosided.py`, `htr/scale_refit.py`, `htr/kl_refit.py`, `htr/w11_kernels.py`, `htr/csrc/htr_w11_kernels.hip`):** Opt-in `generator="rdna24u"` (`GEN_RDNA24U_A = 0xEA4397`, `GEN_RDNA24U_B = 0x6AFD260B`, `h += h << 20`, costing `1× v_mad_u32_u24 + 1× v_lshl_add_u32` with `+0` VGPRs); `rdna24` remains the unchanged default.
- **Full 8-GPU DeepSeek-V4.1 pipeline (`htr/dsv41.py`, `htr/dsv41_calib.py`, `htr/dsv41_encode.py`, `htr/w11_kernels.py`, `htr/csrc/htr_w11_kernels.hip`, `scripts/dsv41_collect_hessians.py`, `scripts/compress_dsv41_engram_lm4.py`, `scripts/run_dsv41_cloud_8gpu.sh`):** Mixed-K per-expert MoE + dense quantization with two-sided `H_out` wavefront BlockLDLQ, split `w2` rates, zero-byte `kl_refit`, HBM3e GPU-resident & lazy rank MoE Hessians, direct HF TP loader, split-pod RunPod Network Volume modes, `lm4` Engram compression, locked v4 8M MaCa calibration scripts, and `gfx1151` mixed-K MoE HIP kernels.
- **Compatibility:** Integer `HTR-W1` (`K2`–`K5`, `rdna24`) wire format and defaults are 100% unchanged and backward-compatible with `v0.2.0`–`v0.4.0`.
- **Regression verification:** CPU-only `python3 -m unittest discover -s tests -v`: **176 tests run, 167 passed, 9 skipped** (the 9 skipped tests are GPU-only `vit_v2` fractional-K, `w11_kernels`, and `sudot4` parity tests).

## v0.4.0: Two-sided Kronecker-Fisher encoding, zero-byte logit-KL refit, `SO4-5.00`, and Spark-X2.6

- **Two-sided Kronecker-Fisher wavefront BlockLDLQ & `H_out` capture (`htr/twosided.py`, `htr/hout.py`, `htr/quantize.py`, `htr/moe_encode.py`):** Opt-in `--twosided` / `--hout` / `--hout-samples` (dense) and `--hout-down` (MoE routed `down_proj` residual-stream sharing) minimizing $\mathrm{tr}(H_{\text{out}} (W - \hat{W}) H_{\text{in}} (W - \hat{W})^T)$ across `16×16` Hadamard-rotated trellis tiles with dense, `128×128` block-diagonal, or diagonal `H_out`, 2D intra-tile CurveTQ weighting, and zero `HTR-W1` wire change (adapted from FITQ, Apache-2.0).
- **Zero-byte post-pack end-to-end logit-KL refit (`htr/kl_refit.py`, `htr-kl-refit`):** Single-epoch cosine teacher logit-KL distillation optimizing existing FP16 `htr_scales` (exact IEEE FP16 round-back, 0 extra bytes) and 1D norm weights while keeping packed `htr_qweight` codes and `htr_su`/`htr_sv` signs 100% bit-identical (inspired by EXL3-KFC, MIT; optional `svh` research mode).
- **Layer-wide shared MoE expert input signs (`--shared-expert-su` / `HTR_SHARED_EXPERT_SU=1`):** Implemented across `htr/encode.py`, `htr/moe_encode.py` (with `PLAN.json` and chunk provenance guards), and `htr/xdna_so4.py` (`make_layer_expert_su()`), enabling single-pass per-token `Act0` FWHT and `topk`-smaller activation scratch in MoE prefill runtimes (inspired by Halogen).
- **XDNA2 `SO4-5.00` (5.000 BPW, `V=2`) backbone codec (`htr/xdna_so4_k5.py`, `htr/csrc/htr_so4_k5.c`):** Extends the `L=11` `vldb.4x32` trellis format to 5.000 BPW (`27.98 dB` Gaussian SQNR, ~`13.8×` lower MSE than `SO4-3.00`) in the same `16 KiB` hardware LUT footprint, with v4 calibration numerics (`allow_tf32=False`, FP64 Cholesky + `eigh` PSD guard, MaCa `2K/4K/8K` dual-stream GPTAQ, CurveTQ, QTIP seam, greedy Hessian-weighted row-scale refit).
- **Spark-X2.6 support in `htr/xdna_so4.py` (PR #2 by `@ElderOrb`):** GeGLU (`mlp_act`), slice partial RoPE (`--rope-style slice` / auto-detected `rope_rot`), fused `q_k_v_proj`, per-head output gate `self_attn.g_proj`, tied-embedding fallback (`model.embedding.weight`), and unit tests.
- **Reference `M=1` split-K `sudot4` (`v_dot4_i32_iu8`) GEMV (`htr/csrc/htr_kernels.cu`, `htr/ops.py`):** Opt-in `HTR_SUDOT4=1` (A8) and `HTR_SUDOT4=2` / `HTR_SUDOT4_RESIDUAL=1` (A15 residual) `M=1` paths; `HTR_SUDOT4=0` (`fdot2`) remains the unchanged default.
- **Inference kernel scope boundary:** `htr/ops.py`, `htr/csrc/htr_kernels.cu`, and `htr/vllm_plugin.py` remain in this repository through `v0.4.0` as reference `HTR-W1` packed-linear code; going forward, new inference kernels and serving runtimes belong in the dedicated serving repos (`HTR-Loom-Serve`, `HTR-vllm`, `HTR-XDNA-server-`).
- **Compatibility:** `HTR-W1` wire format is 100% unchanged and backward-compatible with `v0.2.0`, `v0.3.0`, and `v0.3.1`.
- **Regression verification:** CPU-only `python -m unittest discover -s tests -v`: **161 tests run, 158 passed, 3 skipped** (the 3 skipped tests are GPU-only `sudot4` numerical parity tests in `tests/test_sudot4_gemv.py`).

## v0.3.1: XDNA2 tooling

- **NPU companion codec:** `SO4-3.00` is a sign-separated 4D trellis representation targeting AMD XDNA2 / AIE2P at 3.000 BPW for the packed weight slab. Auxiliary tensors and metadata are additional storage.
- **CPU quantization CLI:** `htr-quantize-xdna` (`htr/xdna_so4.py`) with the JIT-compiled C Viterbi / LDLQ accelerator (`htr/csrc/htr_xdna_viterbi.c`).
- **Export tooling:** Unified decode/prefill slabs, `vldb.4x32` LUT construction, checkpoint metadata, and optional multimodal weight export. See [format and usage](XDNA_SO4.md).
- **Companion runtime:** [HTR-XDNA Server](https://github.com/HawgAuto/htr-xdna-server) owns NPU kernels and serving. Its XRT-independent execution path uses [HRX / Loom](https://github.com/ROCm/hrx-system) tooling and the native AMD runtime; it still requires the Linux `amdxdna` driver.
- **Compatibility:** Additive tooling release. No changes to the existing `HTR-W1` format, `rdna24` decoders, or v0.3.0 calibration artifacts. SO4 checkpoints require the companion SO4 loader; they are not W1 checkpoints.
- **Regression verification:** CPU-only `python -m unittest discover -s tests -v`: **142 tests run, 141 passed, 1 skipped**. All three `tests/test_xdna_so4.py` checks passed: LUT layout, C/NumPy Viterbi parity, and encode/pack/decode round trip. Server performance numbers are recorded by the companion project, not remeasured by this quantizer release.

## v0.3.0

- **Wire & Decoder Compatibility:** `HTR-W1` format and `rdna24` kernels are **100% unchanged and backward-compatible** with `v0.2.0` and `vllm-htr`.
- **Multi-Scale BF16 Self-Gen Calibration Schema:** Full specification ([`docs/CALIBRATION_SCHEMA.md`](CALIBRATION_SCHEMA.md)) and reproducible 3-stage pipeline + verified receipts ([`calibration/v0.3.0/`](../calibration/v0.3.0/)) covering `2,883,584` tokens across `2K`/`4K`/`8K` windows (`768` prompts, `1,089,266` verified unquantized BF16 generated tokens, `44-52%` assistant fraction at every scale).
- **Precision Upgrades (13-Arm Controlled OLMoE Ablation Verified):**
  - `CurveTQ` intra-block curvature weighting (`intra_block_curv=True` in `htr/encode.py`): `-1.96%` combined KL, `-4.02%` assistant KL at zero overhead.
  - `softp_sq_blend` adaptive quadratic MoE Hessians + `ebss_coverage_report()` (`htr/moe_encode.py`): `-21.83%` mean K3 proxy, `-12.66%` tail-expert MSE, `-5.60%` assistant KL.
  - `MaCa` trace-normalized multi-scale Hessian aggregation (`combine_multiscale_hessians()`): `-3.99%` MBPP KL, `-2.54%` Wiki KL.
  - Combined `v0.3.0` recipe (`A6_curv_maca_sq`): `-21.43%` K3 proxy, `-7.22%` GSM8K KL, `-4.19%` MBPP KL, `-3.21%` assistant KL.
- **Tooling & Verification:** NVIDIA CUDA cooperative Viterbi (`htr/vit_v2.py`), chunked single-layer sensitivity screener (`htr/k_screen.py`), and **`139` passing CPU regression tests**.

## v0.2.0: QTIP seam default, opt-in scale refit, cooperative Viterbi acceleration, and cache/reader hardening

Highlights since `v0.1.0-rc.1`:

- **QTIP tail-biting seam (`--seam {htr,qtip}`):** Default for new `htr.quantize` CLI encodes (measured MiMo-9B K3 proxy −9.12%, teacher KL −8.02%); explicit `--seam htr` preserves legacy encode/cache compatibility (required with `--viterbi v1`). Opt-in `--seam` is also exposed in `htr.encode_q38` and `htr.moe_encode` (default `htr`).
- **Opt-in fixed-path FP16 row-scale refit (`--scale-refit`):** Available across `htr.quantize`, `htr.encode_q38`, and `htr.moe_encode` (default OFF, K2–K5, codes/signs preserved, recipe-safe resume).
- **Wave-cooperative Viterbi acceleration (`htr/vit_v2.py`):** Automatic gfx1151 cooperative dispatch (`_AUTO_ROUTES`) plus compile-time specialized `k_group_coop_spec` kernels (zero scratch spills), single-launch GPU backtracking and in-place tail-biting mask, and trimmed pass-1 backpointer allocation — 100% bit-identical to shipped `k_group` with measured full-encode speedups (~1.20× K3, ~1.48× K4, ~2.90× K5).
- **Item 5 router-weighted MoE Hessians (`htr/moe_encode.py`):** Opt-in `--hessian-mode {hard,softp,shrink}` (default `hard`) implementing streaming FP32 soft-p and low-n shrinkage Hessians.
- **Cache & reader safety:** Group cache seed/sign + weight/Hessian SHA-256 verification (`--require-cache-inputs` for strict refusal of legacy caches) in `htr.quantize`; canonical layer-dir Hessian binding; fail-closed `HTR-W1`/`rdna24` wire & generator identity guards in `htr.vllm_plugin`.
- **Verification:** 131/131 CPU regression tests pass in the pinned ROCm image alongside native gfx1151 hardware parity and timing verification.

## v0.1.0rc1: codec and encoder source preview

The release packages HTR's W1 codec, reference encoder, accelerated encoder sources, checkpoint tools, and experimental packed-linear integration. The [source manifest](../provenance/source-snapshot.json) records imported and packaged file hashes; the [prerelease](https://github.com/HawgAuto/HTR/releases/tag/v0.1.0-rc.1) provides an installable source wheel and checksum.

| Component | Included | Verified boundary |
|---|---|---|
| W1 packing, signs, transforms, reference decoder | Python source and wire specification | CPU tests with an independent K2–K5 bitstream oracle |
| Reference Viterbi and matrix encoder | Self-contained PyTorch implementation | Circular-state checks and real encode → safetensors → reopen → exact decoded reconstruction |
| Python package and CLI entry points | Installable wheel, module commands, vLLM plugin registration | Isolated installation and CLI help checks; anonymous clone/download verification |
| Accelerated encoders and packed-linear kernels | CUDA/HIP encoder source, HIP inference source | Source included; native execution of this distributable snapshot has a separate qualification boundary |
| Model conversion and architecture adapters | Dense/head tools and specialized dense/expert adapters | Interfaces and intermediate artifacts documented in [usage](USAGE.md) and [adapters](ADAPTERS.md) |
| Experimental vLLM integration | Plugin and consuming-source snapshot | Complete model/runtime qualification remains separate from the CPU package tests |

The seven CPU tests exercise the shipped reference and packaging. [Saved model experiments](EVIDENCE.md) provide fidelity and performance evidence for their recorded artifacts/runtimes, rather than a fresh benchmark of the source wheel.

## Native runtime checklist

An end-to-end deployment needs:

1. A complete checkpoint with explicit widths, retained-precision tensors, layout identity, and index coverage.
2. Matching loader, native kernels, model adapters, and a pinned compatible runtime build.
3. Native checks of the published checkpoint layout through the actual launch path.
4. Memory accounting that separates weights, auxiliary tensors, KV cache, and runtime workspace.
5. Fidelity/task checks and separate prefill, generation, and full-request measurements under stated conditions.

Model weights, calibration datasets, and deployment images are independently versioned artifacts. Their release-specific inventory and launch instructions belong with those artifacts; this repository documents the reusable HTR implementation.

## Source packaging and documentation

Packaging added the in-package reference Viterbi, explicit input paths, setuptools metadata, and CPU tests while preserving the imported encoder numerics. The documentation refresh reorganizes the findings and moves model-specific tables into a case study. Encoder source, raw evidence, original tests, source provenance, acknowledgments, and license notices remain unchanged by that editorial pass.
