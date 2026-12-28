![Halo Trellis: a copper path woven through a sculptural trellis halo. More model. Fewer weight bytes.](media/hero.png)

# HTR — Halo Trellis (`v0.5.0`)

**More model. Fewer bytes. HTR-W1.1 fractional-K, Ungerboeck `rdna24u`, and 8-GPU DeepSeek-V4.1 quantization.**

**HTR v0.5.0 — Precision low-bit trellis quantization for AMD Strix Halo GPUs and XDNA2 NPUs.**

HTR combines Hessian-aware encoding, rotated trellis quantization, and hardware-aligned codebooks to preserve model fidelity while storing and moving fewer weight bytes across AMD Strix Halo GPUs (`HTR-W1`) and XDNA2 / AIE2P NPUs (`SO4-3.00` / `SO4-5.00`).

The goal is practical: **more model in memory, less weight traffic per generated token, and precision where it matters.**

HTR was inspired by `exlr8` and builds on work by the ExLlamaV3/EXL3, QTIP, QuIP/QuIP#, GPTQ/LDLQ, FITQ, EXL3-KFC, Halogen, and CIRU authors. We gratefully acknowledge that foundation; our [lineage and technical differences](docs/LINEAGE.md) explain how HTR specializes the codebook, checkpoint format, and execution path for Strix Halo.

[What's new in v0.5.0](#whats-new-in-v050) · [What's new in v0.4.0](#whats-new-in-v040) · [What's new in v0.3.1](#whats-new-in-v031) · [Calibration schema](docs/CALIBRATION_SCHEMA.md) · [Findings & evidence](docs/EVIDENCE.md) · [How it works](docs/METHODOLOGY.md) · [Get started](docs/USAGE.md) · [Format specification](docs/FORMAT.md) · [XDNA2 NPU (`SO4-3.00` / `SO4-5.00`)](docs/XDNA_SO4.md) · [Research & references](docs/REFERENCES.md)

## What's new in v0.5.0

`v0.5.0` introduces **HTR-W1.1 fractional-K quantization (`K1.00`–`K5.00`)**, the **Ungerboeck-tuned `rdna24u` generator**, and the **full 8-GPU DeepSeek-V4.1 quantization pipeline** — while keeping integer `HTR-W1` (`K2`–`K5`) wire streams and `rdna24` defaults **100% bit-identical and backward-compatible**:

| Upgrade | What it does | How to use |
|---|---|---|
| **HTR-W1.1 fractional-K wire & CUDA/HIP cooperative Viterbi** (`htr/wire.py`, `htr/vit_v2.py`) | Extends `HTR-W1` to quarter-bit rates `k4 ∈ {4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32}` (`K1.00`–`K5.00`) via a periodic 4-step `K4_SCHED` shift schedule and variable-K MoE pools (`pack_moe_pool` / `dequant_moe_expert`). Measured `gfx1151` QTIP-seam Gaussian SQNR: `K1.00=5.64`, `K1.50=8.64`, `K2.00=11.59`, `K2.50=14.53`, `K3.00=17.43` dB. Integer rates `K2`–`K5` produce bit-identical `HTR-W1` streams | Pass fractional `K` (e.g., `K=1.5`, `K=2.5`) to `htr.wire`, `htr.vit_v2`, `htr.encode`, `htr.twosided`, or `htr.dsv41` |
| **Ungerboeck-tuned `rdna24u` generator** (`htr/wire.py`, `htr/encode.py`, `htr/twosided.py`, `htr/scale_refit.py`, `htr/kl_refit.py`, `htr/w11_kernels.py`) | Opt-in generator `rdna24u` (`GEN_RDNA24U_A = 0xEA4397`, `GEN_RDNA24U_B = 0x6AFD260B`, `h += h << 20`) costing `1× v_mad_u32_u24 + 1× v_lshl_add_u32` with `+0` VGPRs on RDNA 3.5; `rdna24` remains the unchanged default | Pass `generator="rdna24u"` to encoder, refit, wire, or `htr.w11_kernels` APIs |
| **Full 8-GPU DeepSeek-V4.1 pipeline & mixed-K HIP kernels** (`htr/dsv41*.py`, `htr/w11_kernels.py`, `htr/csrc/htr_w11_kernels.hip`, `scripts/dsv41_*.py`, `scripts/run_dsv41_cloud_8gpu.sh`) | End-to-end mixed-K MoE + dense quantization driver with two-sided `H_out` wavefront BlockLDLQ, split `w2` rates, HBM3e GPU-resident & lazy rank MoE Hessians, direct HF TP loader, split-pod RunPod Network Volume modes, `lm4` Engram compression (`scripts/compress_dsv41_engram_lm4.py`), locked v4 8M MaCa calibration scripts, and `gfx1151` mixed-K MoE HIP kernels | See `scripts/run_dsv41_cloud_8gpu.sh`, `htr/dsv41_encode.py`, and `scripts/dsv41_collect_hessians.py` |

## What's new in v0.4.0

`v0.4.0` adds **two-sided Kronecker-Fisher wavefront encoding**, **zero-byte end-to-end logit-KL refit**, **layer-wide MoE input sign sharing**, **XDNA2 `SO4-5.00` (5.000 BPW) backbone quantization**, **Spark-X2.6 NPU support**, and **reference `M=1` `sudot4` GEMV kernels** — while keeping the **`HTR-W1` wire format 100% backward-compatible**:

| Upgrade | What it does | How to use |
|---|---|---|
| **Two-sided Kronecker-Fisher wavefront BlockLDLQ & `H_out` capture** (`htr/twosided.py`, `htr/hout.py`) | Minimizes $\mathrm{tr}(H_{\text{out}} (W - \hat{W}) H_{\text{in}} (W - \hat{W})^T)$ over HTR's `16×16` Hadamard-rotated trellis blocks with dense, `128×128` block-diagonal, or diagonal `H_out`, 2D intra-tile CurveTQ curvature weighting, and zero-extra-capture dense residual-stream `H_out` reuse across all routed MoE `down_proj` experts — **zero `HTR-W1` wire change** (adapted from FITQ, Apache-2.0) | Dense: `htr-quantize ... --twosided [--hout path.pt] [--hout-samples 1]`<br>MoE: `python -m htr.moe_encode ... --hout-down hout_by_layer.pt` |
| **Zero-byte post-pack end-to-end logit-KL scale & norm refit** (`htr/kl_refit.py`, `htr-kl-refit`) | Refits existing FP16 per-row trellis scales (`htr_scales`) with exact IEEE FP16 round-back and 1D norm weights (`*norm*.weight`) via single-epoch cosine teacher logit-KL distillation while keeping packed trellis codes (`htr_qweight`) and RHT signs (`htr_su`, `htr_sv`) **100% bit-identical** (inspired by EXL3-KFC, MIT; optional research `svh` mode) | `htr-kl-refit --teacher <bf16_dir> --quantized <htr_dir> --out <out_dir> --calib <corpus.txt>` |
| **Layer-wide shared MoE expert input signs (`--shared-expert-su`)** (`htr/encode.py`, `htr/moe_encode.py`, `htr/xdna_so4.py`) | Shares one layer-wide input RHT sign vector `su` across all routed experts' `gate`/`up` projections while keeping independent per-expert output signs `sv`, enabling single-pass per-token `Act0` FWHT and `topk`-smaller activation scratch in MoE prefill runtimes (inspired by Halogen). Enforced via `PLAN.json` and chunk provenance checks | Pass `--shared-expert-su` or set `HTR_SHARED_EXPERT_SU=1` in `htr.moe_encode` (or `xdna_so4.make_layer_expert_su()`) |
| **HTR-XDNA `SO4-5.00` (5.000 BPW, `V=2`) backbone codec & C Viterbi accelerator** (`htr/xdna_so4_k5.py`, `htr/csrc/htr_so4_k5.c`, [`docs/XDNA_SO4.md`](docs/XDNA_SO4.md)) | Extends the XDNA2 `L=11` `vldb.4x32` trellis format to **5.000 BPW** (**27.98 dB** Gaussian SQNR, ~`13.8×` lower MSE than `SO4-3.00`) in the exact same `16 KiB` hardware LUT footprint, with v4 calibration numerics (`allow_tf32=False`, FP64 Cholesky + `eigh` PSD guard, MaCa `2K/4K/8K` dual-stream GPTAQ, CurveTQ, QTIP seam, greedy Hessian-weighted row-scale refit) | Import `htr.xdna_so4_k5` for 100%-active dense NPU backbones (`LFM3-1.7B`, `LFM3-Omni-2B`, `Qwen4-35B-A3B` backbone) |
| **Spark-X2.6 support for XDNA `SO4`** (`htr/xdna_so4.py`, PR #2 by `@ElderOrb`) | Adds GeGLU (`mlp_act`), slice partial RoPE (`--rope-style slice` / auto-detected `rope_rot`), fused `q_k_v_proj`, per-head output gate `self_attn.g_proj`, tied-embedding fallback (`model.embedding.weight`), and manifest metadata + unit tests | Automatic on Spark checkpoints in `htr-quantize-xdna` (or explicit `--rope-style slice`) |
| **Reference `M=1` split-K `sudot4` INT8-activation GEMV** (`htr/csrc/htr_kernels.cu`, `htr/ops.py`) | Adds opt-in `v_dot4_i32_iu8` `M=1` GEMV paths (`HTR_SUDOT4=1` A8 and `HTR_SUDOT4=2` / `HTR_SUDOT4_RESIDUAL=1` A15 residual; `linear_sudot4()`) for `HTR-W1` while keeping `HTR_SUDOT4=0` (`fdot2`) as the unchanged default | Set `HTR_SUDOT4=1` or `HTR_SUDOT4=2` with `htr.ops.linear()` / `linear_sudot4()` |

> **Repository scope & serving boundary:** **This repository quantizes; companion servers serve.** While `htr/ops.py`, `htr/csrc/htr_kernels.cu` (including the `v0.4.0` `sudot4` kernels), and `htr/vllm_plugin.py` remain here as reference `HTR-W1` packed-linear code, **going forward all new inference kernels and serving runtimes live in the dedicated serving repositories**:
> - **[`HawgAuto/HTR-Loom-Serve`](https://github.com/HawgAuto/HTR-Loom-Serve)** — bare-host native C++20 GPU / GPU+NPU server for Strix Halo
> - **[`HawgAuto/HTR-vllm`](https://github.com/HawgAuto/HTR-vllm)** — vLLM ROCm serving fork for `HTR-W1`
> - **[`HawgAuto/HTR-XDNA-server-`](https://github.com/HawgAuto/HTR-XDNA-server-)** — XRT-independent, zero-GPU AMD XDNA2 NPU server (built with [HRX / Loom](https://github.com/ROCm/hrx-system))

## What's new in v0.3.1

**The XDNA tooling release.** HTR brought hardware-native **3.000 BPW `SO4-3.00`** quantization to AMD XDNA2 / AIE2P NPUs, alongside the existing GPU-oriented `HTR-W1` codec.

- **Quantize without a GPU:** `htr-quantize-xdna` combines a CPU encoder with an automatically compiled AVX-512 Viterbi / LDLQ C accelerator.
- **Pack once, serve prefill and decode:** A unified `weights_so4.bin` slab, hardware-native `vldb.4x32` lookup table, and explicit checkpoint metadata target the AIE2P execution path.
- **Go from weights to an API:** Export checkpoints for **[HTR-XDNA Server](https://github.com/HawgAuto/HTR-XDNA-server-)**, the XRT-independent, zero-GPU text / multimodal / Decisions API server. Its NPU kernels and native runtime use **[HRX / Loom tooling](https://github.com/ROCm/hrx-system)**.
- **Start with ready-made models:** Published LFM3-1.7B, LFM3-Omni-2B, and d1-Omni-2B SO4 checkpoints are linked in the [XDNA format and usage guide](docs/XDNA_SO4.md).
- **Keep existing GPU checkpoints:** `SO4-3.00` is a separate companion format, not a change to `HTR-W1` or the `rdna24` decoders.

```bash
htr-quantize-xdna --model /path/to/model --out /path/to/model-HTR-SO4 \
  --calib /path/to/calibration.txt --export-unified
```

## What's new in v0.3.0

`v0.3.0` was a major precision and tooling upgrade for large Mixture-of-Experts (MoE) and hybrid-attention quantization — pairing **five controlled-ablation encoder/solver upgrades**, **NVIDIA CUDA cooperative Viterbi** alongside RDNA 3.5, and our complete **Multi-Scale True-BF16 Self-Gen Calibration Schema** while keeping the **`HTR-W1` wire format and `rdna24` decoders 100% unchanged and backward-compatible**:

| Upgrade | Measured impact | How to use |
|---|---|---|
| **Multi-Scale True-BF16 Self-Gen Calibration Schema** ([`docs/CALIBRATION_SCHEMA.md`](docs/CALIBRATION_SCHEMA.md), [`calibration/v0.3.0/`](calibration/v0.3.0/)) | **`2,883,584` tokens** across `2K` (`1,024x2048`), `4K` (`128x4096`), and `8K` (`32x8192`) windows (`81,624` unique tokens), **`44-52%` active assistant tokens at every scale**, `768` deterministic self-gen prompts (`1,089,266` verified unquantized BF16 tokens via `teacher_cert`, `0` failed / `0` looped), and `297` distinct `wikitext-2` train articles | Run the published 3-step pipeline in [`calibration/v0.3.0/`](calibration/v0.3.0/) (`build_v3_prompt_manifest.py` -> `run_bf16_selfgen.py` -> `build_v3_calib_and_eval_packs.py`). |
| **CurveTQ intra-block curvature weighting** (`htr/encode.py`) | **-1.96% combined KL**, **-4.02% assistant KL**, **-3.07% GSM8K KL**, and **-1.89% long-4K KL** on controlled OLMoE-1B-7B K3 ablations (`98,244` tokens) at **zero wall-time overhead** (`1319s` vs `1330s`) | Pass `intra_block_curv=True` to `htr.encode.encode_group` / `encode_matrix` (orthogonal to seam & scale refit). |
| **`softp_sq_blend` MoE Hessians + EBSS audit** (`htr/moe_encode.py`) | Exact $p_e(x)^2$ output-variance weighting with adaptive linear-`softp` shrinkage floor (`N_eff` / `n0`) for rare experts: **-21.83% mean K3 proxy error**, **-12.66% tail-expert MSE**, **-5.60% assistant KL**, and **-2.27% long-4K KL** vs `v0.2.0` `softp` | Use `hess_mode="softp_sq_blend"` (`floor_alpha=0.05`, `n0=256`) and audit per-layer routing coverage via `ebss_coverage_report()`. |
| **MaCa multi-scale Hessian aggregation** (`htr/moe_encode.py`) | Trace-normalizes `2K` / `4K` / `8K` Hessians before blending (`w2, w4, w8`) so long-context sparse/DSA layers are never drowned out by 2K token counts: **-3.99% MBPP code KL**, **-2.54% WikiTest KL**, **-2.83% assistant KL** | Combine scale Hessians via `combine_multiscale_hessians()` (e.g. `weights=(0.50, 0.28, 0.22)`). |
| **Combined `v0.3.0` MoE recipe** (`CurveTQ` + `MaCa` + `softp_sq_blend`) | **-21.43% mean K3 proxy**, **-12.49% tail-expert MSE**, **-7.22% GSM8K math KL** (best across all 13 arms), **-4.19% MBPP code KL**, and **-3.21% assistant KL** at identical wire bytes | Locked default recipe for ERNIE-5.5 v3; validated via 13-arm controlled OLMoE ablation (see [Findings & evidence](docs/EVIDENCE.md)). |
| **NVIDIA CUDA cooperative Viterbi** (`htr/vit_v2.py`) | Extends `v0.2.0`'s wave-cooperative DP + single-launch GPU backtracking & tail-biting mask to **NVIDIA CUDA (`sm_80`/`sm_86`/`sm_89`/`sm_90`)** with **100% bit-identity** to `k_group` — enabling fast multi-GPU cloud encoding on `A40` / `H100` / `RTX 3090` | Automatic via `viterbi_auto()` on both ROCm (`gfx1151`) and CUDA GPUs. |
| **Chunked single-layer sensitivity screener** (`htr/k_screen.py`) | Memory-bounded single-layer BF16-swap $\Delta\text{KL}_L / \text{GiB}$ screener & greedy budget selector (`select_layers_for_budget()`) for principled selective `K3 -> K4` promotion | Import `htr.k_screen` to rank layers by KL gain per extra GiB. |

> **Ablation discipline:** In our 13-arm controlled OLMoE ablation ([`docs/EVIDENCE.md`](docs/EVIDENCE.md)), we also tested QEP, GPTAQ, and aggressive assistant-token upweighting (`asst_alpha=1.0`). GPTAQ degraded assistant KL (`+1.34%`) and `delta_nll` (`+39%`) on sparse MoE, and `asst_alpha=1.0` hurt `wiki_test` (`+2.75%`), so they were intentionally left out of the default recipe.

### Flagship proof of concept: `ERNIE-5.5-Flash-Preview-HTR v3`

To prove `HTR v0.3.0` end-to-end at frontier MoE scale, we quantized the full **`558.4 GiB`** unquantized BF16 [`baidu/ERNIE-5.5-Flash-Preview`](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) (43 layers, 512 routed experts/layer, 6 MLA-DSA sparse attention layers, `201,216` vocab) down to **`101.87 GiB`** (**`5.48x`** compression, pure All-K3 routed experts + K5 trunk/`lm_head`, zero wire change) using the locked `HTR v0.3.0` recipe (`CurveTQ` + `MaCa` + `softp_sq_blend` + Multi-Scale `2K/4K/8K` BF16 Self-Gen Calibration) — published at **[`hstolte/ERNIE-5.5-Flash-Preview-HTR` (`v3`)](https://huggingface.co/hstolte/ERNIE-5.5-Flash-Preview-HTR/tree/v3)** (raw artifact: [`evidence/ernie55-v3-verified.json`](evidence/ernie55-v3-verified.json)):

| Exact BF16 Teacher Verification Suite | Tokens | `PPL (BF16 -> HTR v3)` | `delta_nll` | Exact KL | Top-1 Agreement |
|---|---:|---|---:|---:|---:|
| **Held-out `v3_2048` — Assistant generation** | `17,341` | `4.118 -> 4.206` *(pack)* | `+0.02124` | **`0.01430`** | **`94.97%`** *(96.24% factual)* |
| **Held-out `v3_8192` — 8K Assistant generation** | `23,884` | `3.202 -> 3.365` *(pack)* | `+0.04969` | **`0.02179`** | **`91.33%`** *(full 8K DSA)* |
| **Legacy `eval_2048`** (`reasoning`, `code`, `agentic`, `prose`, `zh`) | `131,008` | `11.124 -> 11.291` | `+0.01488` | **`0.16935`** | **`90.64%`** *(95.73% STEM)* |
| **Legacy `eval_4096`** (`code_4k`, `reasoning_4k`, `prose_zh_4k`, `agentic_4k`) | `32,760` | `26.688 -> 26.491` | **`-0.00743`** | `0.31560` | `86.33%` *(94.25% `code_4k`)* |
| **`wikitext2_2048`** *(only `7.8%` Wiki calib across `297` articles)* | `65,504` | `2.145 -> 2.401` | `+0.11266` | `0.17119` | `89.24%` |

- **Mean target K3 proxy error:** `0.00654` across all 42 MoE layers (`21,504` routed experts); **`lm_head` K5 proxy:** `0.00003` (`201,216 x 4,096`).
- **Fits single-box AMD Strix Halo (128 GiB unified memory) at 1M context** with [`HTR-vllm`](https://github.com/HawgAuto/HTR-vllm) or [`HTR-Loom-Serve`](https://github.com/HawgAuto/HTR-Loom-Serve) alongside the bundled `5.14 GiB` 3-layer DSpark K2 speculative drafter.

### AMD XDNA2 NPU Codecs (`SO4-3.00` & `SO4-5.00`)

HTR ships both **`SO4-3.00` (3.000 BPW, `V=4`)** and **`SO4-5.00` (5.000 BPW, `V=2`)** sign-separated trellis quantizers and AVX-512 Viterbi/LDLQ C accelerators for **AMD XDNA2 / AIE2P NPUs** (`htr/xdna_so4.py`, `htr/xdna_so4_k5.py`, `htr/csrc/htr_xdna_viterbi.c`, `htr/csrc/htr_so4_k5.c`, [`docs/XDNA_SO4.md`](docs/XDNA_SO4.md)):

- **Hardware-native `vldb.4x32` LUT:** `L=11` (`2,048` states, `16 KiB` duplicated-bank LUT), `K_shift=8`, both-side RHT-128, 16-col Block-LDLQ + CurveTQ + GPTAQ, and a single unified weight slab shared bit-identically by decode and prefill.
- **Broad architecture coverage:** Supports standard Transformers, LFM3 / Omni multimodal models, and Spark-X2.6 (GeGLU, slice partial RoPE, fused `q_k_v_proj`, `g_proj`).
- **NPU serving runtime & published checkpoints:** Served zero-GPU on Strix Halo NPU via **[`HawgAuto/HTR-XDNA-server-`](https://github.com/HawgAuto/HTR-XDNA-server-)** with pre-quantized checkpoints [`hstolte/LFM3-1.7B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-1.7B-HTR-SO4), [`hstolte/LFM3-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-Omni-2B-HTR-SO4), and [`hstolte/d1-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/d1-Omni-2B-HTR-SO4).

## What HTR brings

- **A useful low-bit range.** K2–K5 `HTR-W1` trellis streams for GPUs plus `SO4-3.00` and `SO4-5.00` codecs for XDNA2 NPUs, with per-tensor policies and retained-precision tensors where needed.
- **Calibration-aware fidelity.** Randomized Hadamard transforms condition the weights; one-sided or two-sided Kronecker-Fisher block-LDLQ feedback, tail-biting Viterbi search, and zero-byte post-pack logit-KL refit preserve teacher distributions.
- **Compact, explicit storage.** `HTR-W1` stores K bits per weight plus FP16 row scales and packed signs. Circular streams avoid a separate initial-state record for every tile.
- **RDNA & XDNA2 hardware alignment.** `RDNA24` procedural reconstruction avoids large per-weight lookup tables on GPU; `SO4` targets AIE2P's `16 KiB` `vldb.4x32` hardware LUT on NPU.
- **An inspectable toolchain.** CPU reference code, CUDA/HIP encoder sources, AVX-512 C accelerators, checkpoint tools, format documentation, tests, and saved experimental data are all here.

![HTR pipeline: condition weights using calibration and Hadamard transforms, encode with block-LDLQ and Viterbi, then reconstruct for GEMV or GEMM.](media/method-map.png)

## Findings at a glance

The measurements below come from our published [dense 9B case study](docs/case-studies/dense-9b.md). They illustrate the design's benefits with explicit controls and workloads.

| Finding | Measured result | Why it matters |
|---|---|---|
| Better fidelity per bit in the codec screen | K4 HTR: **56.10% lower teacher KL** at **5.80% fewer target bits** than the tested GPTQ4-g128 control | Lower teacher divergence without buying it with a larger target representation |
| Higher fidelity at the same bit budget | K3 HTR: **40.03% lower teacher KL** than the rotated scalar LDLQ control, both at **3.003299 target bpw** | Improves on a rotation-and-feedback scalar baseline without more target bits |
| Fidelity survives packing | K4 trunk + K4 head: packed **PPL 9.047606**, compared with **9.019484** for the BF16 teacher and **9.048045** for the fake-quantized reconstruction | The real packed checkpoint closely tracks the encoder's reconstruction |
| Faster generation on Radeon 8060S | K4/K4-head and K3/K4-head achieved **3.14× / 3.75×** the BF16 wall-generation rate in the recorded single-sequence test | Fewer weight bytes translated into an end-to-end generation benefit on the target hardware |

Teacher KL measures distribution fidelity, not task accuracy; target bpw covers the quantized subset. The serving results are historical, use a 16-token prompt and 256 output tokens, and include prompt time. Prefill was slower in that test. [Full conditions, all controls, repetitions, and current verification scope](docs/EVIDENCE.md) are published alongside the results.

![Teacher fidelity versus target bitrate for all twelve quantized codec-screen rows. HTR is highlighted; the exact controls and values remain in the linked evidence.](media/codec-fidelity.png)

[Explore the chart and full measurements →](docs/EVIDENCE.md)

## Get started

Use a Python environment with PyTorch, Safetensors, and Transformers installed for your platform. Keep your existing platform-specific ROCm/CUDA PyTorch build.

```bash
git clone https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer.git
cd HTR-HaloTrellis-Quantizer
python -m pip install --no-build-isolation --no-deps .
python -m unittest discover -s tests -v
python -m htr.quantize --help
```

The CPU regression tests run without a GPU and include real matrix encode → safetensors → reopen → decode round trips, two-sided Kronecker-Fisher wavefront checks, zero-byte logit-KL refit checks, shared-expert sign provenance checks, and XDNA `SO4` C/NumPy parity checks. [Usage](docs/USAGE.md) covers the matrix API, checkpoint encoding, calibration, output heads, and architecture-specific adapters.

**Current release: v0.4.0.** See [component status](docs/RELEASE_STATUS.md) for the full release history (`v0.1.0-rc.1` through `v0.4.0`), verified paths, and companion serving boundaries. Model weights and calibration datasets are not bundled.

## Explore the implementation

| Area | Entry points |
|---|---|
| `HTR-W1` packing, codebook, transforms, reference decoding | [`htr/wire.py`](htr/wire.py) · [Format](docs/FORMAT.md) |
| XDNA2 NPU `SO4-3.00` & `SO4-5.00` codecs, C Viterbi accelerators, slab packer | [`htr/xdna_so4.py`](htr/xdna_so4.py) · [`htr/xdna_so4_k5.py`](htr/xdna_so4_k5.py) · [`htr/csrc/htr_xdna_viterbi.c`](htr/csrc/htr_xdna_viterbi.c) · [`htr/csrc/htr_so4_k5.c`](htr/csrc/htr_so4_k5.c) · [XDNA SO4 Spec](docs/XDNA_SO4.md) |
| One-sided & two-sided Kronecker-Fisher encoding, `H_out` capture, scale/KL refit, & `HadaSmooth` QAT/fold | [`htr/encode.py`](htr/encode.py) · [`htr/twosided.py`](htr/twosided.py) · [`htr/hout.py`](htr/hout.py) · [`htr/scale_refit.py`](htr/scale_refit.py) · [`htr/kl_refit.py`](htr/kl_refit.py) · [`htr/hadasmooth.py`](htr/hadasmooth.py) · [Methodology](docs/METHODOLOGY.md) |
| Reference and cooperative Viterbi search (ROCm & CUDA) | [`htr/reference.py`](htr/reference.py) · [`htr/vit_v2.py`](htr/vit_v2.py) |
| Checkpoint conversion, heads, sensitivity screening, and MoE/Q38 adapters | [`htr/quantize.py`](htr/quantize.py) · [`htr/lmhead.py`](htr/lmhead.py) · [`htr/k_screen.py`](htr/k_screen.py) · [`htr/encode_q38.py`](htr/encode_q38.py) · [`htr/moe_encode.py`](htr/moe_encode.py) |
| Reference `HTR-W1` packed-linear kernels & experimental vLLM plugin *(frozen scope; new serving kernels live in companion servers)* | [`htr/ops.py`](htr/ops.py) · [`htr/csrc/htr_kernels.cu`](htr/csrc/htr_kernels.cu) · [`htr/vllm_plugin.py`](htr/vllm_plugin.py) |
| Research & references | [Published research & citations](docs/REFERENCES.md) · [Lineage](docs/LINEAGE.md) |
| Results and reproducible checks | [Findings](docs/EVIDENCE.md) · [Case study](docs/case-studies/dense-9b.md) · [`evidence/`](evidence/) · [`tests/`](tests/) |

## Research & references

HTR's codec, solver, and multi-scale MoE calibration pipeline draw directly from published quantization research — including **GPTQ** ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323)), **QuIP / QuIP#** ([arXiv:2307.13304](https://arxiv.org/abs/2307.13304), [arXiv:2402.04396](https://arxiv.org/abs/2402.04396)), **QTIP** ([arXiv:2406.11235](https://arxiv.org/abs/2406.11235)), **CurveTQ** ([arXiv:2610.09212](https://arxiv.org/abs/2610.09212)), **MaCa** ([arXiv:2602.07465](https://arxiv.org/abs/2602.07465)), **MoEQuant** ([arXiv:2505.03804](https://arxiv.org/abs/2505.03804)), **Self-Calibration** ([arXiv:2410.17170](https://arxiv.org/abs/2410.17170)), **FITQ** (two-sided Kronecker-Fisher wavefront LDLQ), **EXL3-KFC** (post-pack logit-KL refit), and controlled ablations against **GPTAQ** ([arXiv:2504.02692](https://arxiv.org/abs/2504.02692)) and **QEP** ([arXiv:2504.09629](https://arxiv.org/abs/2504.09629)).

See **[`docs/REFERENCES.md`](docs/REFERENCES.md)** for the full paper-to-code mapping table and **[`docs/LINEAGE.md`](docs/LINEAGE.md)** for open-source lineage (`EXL3`, `exlr8`, `FITQ`, `EXL3-KFC`, `Halogen`, `CIRU`).

## Acknowledgments and license

See [Lineage and acknowledgments](docs/LINEAGE.md) for upstream credits and source-reuse disclosures, and [HTR versus EXL3](docs/LINEAGE.md#htr-and-exl3-what-actually-differs) for the codebook, format, and RDNA execution differences.

HTR code is [MIT licensed](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) and source-model licenses retain their own scope. [Artwork, chart sources, and typography](media/README.md).
