# Research & References

HTR builds directly on published post-training quantization, trellis coding, MoE calibration, and self-calibration research. This page maps each technique in **HTR (`v0.1` – `v0.3.0`)** — including methods we implemented, ablated, and deliberately kept opt-in — to its underlying research literature.

For open-source implementation lineage and code-reuse disclosures (`exlr8`, `ExLlamaV3 / EXL3`), see [Lineage & Acknowledgments](LINEAGE.md).

---

## 1. Foundational Quantization, Incoherence & Trellis Coding

| Method | Paper & Authors | Venue / Link | How it connects to HTR |
|---|---|---|---|
| **GPTQ / LDLQ** | E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | ICLR 2023 · [arXiv:2210.17323](https://arxiv.org/abs/2210.17323) | Calibration-derived second-order Hessian objective and blockwise LDLQ error feedback (`htr/encode.py`). |
| **QuIP** | J. Chee, Y. Cai, V. Kuleshov, C. De Sa, *QuIP: 2-Bit Quantization of Large Language Models With Guarantees* | NeurIPS 2023 · [arXiv:2307.13304](https://arxiv.org/abs/2307.13304) | Orthogonal incoherence processing and theoretical adaptive-rounding guarantees for ultra-low-bit weights. |
| **QuIP#** | A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa, *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* | ICML 2024 · [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Randomized Hadamard transforms (`blk_had_cols` in `htr/wire.py`) for fast $O(n \log n)$ weight/Hessian incoherence. |
| **QTIP** | A. Tseng, Q. Sun, D. Hou, C. De Sa, *QTIP: Quantization with Trellises and Incoherence Processing* | NeurIPS 2024 · [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) | Lookup-free bitshift trellis coding, state/bit decoupling, and the tail-biting seam (`--seam qtip`, default since `v0.2.0`). |

---

## 2. Precision Trellis Search, Multi-Scale & MoE Calibration (`v0.3.0`)

| Method | Paper & Authors | Venue / Link | How it connects to HTR `v0.3.0` |
|---|---|---|---|
| **CurveTQ** | *CurveTQ: Rotation-Free Trellis Quantization of LLM Weights via Curvature-Weighted Search* | [arXiv:2610.09212](https://arxiv.org/abs/2610.09212) | Motivates `intra_block_curv=True` in `htr/encode.py`: weights per-column Viterbi branch metrics by exact intra-block Cholesky diagonal curvature (`-1.96%` combined KL, `-4.02%` assistant KL at zero overhead, while retaining HTR's Hadamard-rotated `HTR-W1` wire format). |
| **MaCa (Matryoshka Calibration)** | S. Son et al. (Samsung Research), *On the Importance of a Multi-Scale Calibration for Quantization* | [arXiv:2602.07465](https://arxiv.org/abs/2602.07465) | Motivates `combine_multiscale_hessians()` in `htr/moe_encode.py`: trace-normalizes `2K` / `4K` / `8K` Hessians before blending so long-context sparse/DSA layers retain balanced curvature (`-3.99%` MBPP KL, `-2.54%` Wiki KL). |
| **MoEQuant (EBSS & Affinity Guidance)** | X. Hu, Z. Chen, D. Yang, Z. Xu, C. Xu, Z. Yuan, S. Zhou, J. Yu, *MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance* | ICML 2025 · [arXiv:2505.03804](https://arxiv.org/abs/2505.03804) | Motivates router-affinity weighted MoE Hessians (`softp` / `softp_sq_blend` with adaptive shrinkage floor for rare experts: `-21.83%` mean K3 proxy, `-12.66%` tail-expert MSE) and per-layer effective sample-size auditing (`ebss_coverage_report()` in `htr/moe_encode.py`). |
| **Self-Calibration** | *Self-calibration for Language Model Quantization and Pruning* | [arXiv:2410.17170](https://arxiv.org/abs/2410.17170) | Motivates the **HTR v0.3.0 True-BF16 Self-Gen Calibration Schema** ([`docs/CALIBRATION_SCHEMA.md`](CALIBRATION_SCHEMA.md), `calibration/v0.3.0/run_bf16_selfgen.py`), generating on-policy completions from the unquantized BF16 teacher (`teacher_cert`). |
| **Calibration Data Impact** | M. Williams, N. Aletras, *On the Impact of Calibration Data in Post-training Quantization and Pruning* | [arXiv:2311.09755](https://arxiv.org/abs/2311.09755) | Empirical motivation for broad, diverse, multi-domain calibration (`297` distinct Wikipedia articles, active assistant traces across `2K`/`4K`/`8K`, bilingual/code/agentic coverage) instead of narrow single-corpus calibration. |

---

## 3. Ablated & Opt-In / Rejected Methods (Controlled MoE Evidence)

We also implemented and evaluated sequential error-compensation methods on our 13-arm `OLMoE-1B-7B` K3 ablation testbed ([`docs/EVIDENCE.md`](EVIDENCE.md)):

| Method | Paper & Authors | Venue / Link | HTR `v0.3.0` Status & Finding |
|---|---|---|---|
| **GPTAQ** | Y. Li, R. Yin, D. Lee, S. Xiao, P. Panda, *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration* | ICML 2025 · [arXiv:2504.02692](https://arxiv.org/abs/2504.02692) | Implemented as `apply_gptaq_shift()` in `htr/encode.py` (arm `A5b`). Kept **opt-in / off by default** on sparse MoE after controlled ablations showed `+1.34%` assistant KL regression and `+39%` `delta_nll` vs baseline. |
| **QEP** | Y. Arai, Y. Ichikawa, *Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization* | [arXiv:2504.09629](https://arxiv.org/abs/2504.09629) | Evaluated in arm `A5a` (`alpha=0.25`). Kept **out of the default MoE recipe** after yielding only marginal combined KL gain compared to `CurveTQ` + `MaCa` + `softp_sq_blend`. |

---

## 4. Open-Source Systems Lineage

- **ExLlamaV3 / EXL3** — [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (trellis codec & quantization engineering)
- **exlr8** — [kindlingai/exlr8](https://github.com/kindlingai/exlr8) (format-and-engine co-design inspiration)
- **Halogen (`peonist-ai` / `HT4`)** — [peonist-ai/halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server) · [peonist-ai/halogen-qwen4-35b-a3b-ht4](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4) (directly inspired layer-wide `--shared-expert-su` / `HTR_SHARED_EXPERT_SU=1` Hadamard sign sharing across routed MoE experts, commit `8efa602`, and `FP8G` PLE compression)
- **CIRU (`ciru-ai` / `Ciru G4`)** — [ciru-ai](https://github.com/ciru-ai) · [jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4) (Strix Halo RDNA 3.5 `gfx1151` low-bit kernel and `Wave32-SoA` layout co-design lineage)
