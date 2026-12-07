# HTR-XDNA `SO4-3.00` Format Specification

`HTR-XDNA-SO4-3.00` is the AMD XDNA2 / AIE2P NPU companion wire format to `HTR-W1`. Where `HTR-W1` targets RDNA 3.5 GPUs with a 16-bit procedural `rdna24` trellis, **`SO4-3.00`** is a **3.000 bits-per-weight** 4D sign-separated trellis codec tailored specifically to the AIE2P vector unit's native **`vldb.4x32`** parallel table-lookup instruction and **`8x8` INT8xINT8 MMA** tiles.

Runtime execution, AIE2P kernel generators, INT8 paged KV cache, and OpenAI / Multimodal / Decisions serving live in **[`HawgAuto/htr-xdna-server`](https://github.com/HawgAuto/htr-xdna-server)**.

## Codec Parameters

| Parameter | Value | Purpose |
|---|---|---|
| State width `L` | `11` bits (`S = 2,048` states) | Fits the entire magnitude codebook in a `16 KiB` AIE2P local memory bank |
| Shift width `K_shift` | `8` bits/step (`1 byte` emitted per 4D vector) | Byte-aligned stream; `3` history bits carry across steps |
| Vector dimension `V` | `4` weights per step | Matches `vldb.4x32` 4-byte lane lookup (`32 bits / lookup`) |
| Sign separation | `4` explicit sign bits per step (`1 bit/weight`) | Doubles effective state density (codebook stores non-negative magnitudes `[0..127]`) |
| Effective bitrate | `(8 + 4) / 4 = 3.000 BPW` | Zero padding overhead inside the weight slab |
| Circular ring length `T` | `64` steps (`256` weights = four `8x8` tiles) | QTIP tail-biting ring: `state[t] = ((b[t-1] & 7) << 8) | b[t]` |
| Codebook scale `S_cb` | `32.0` (`int8` `[0..127]` -> `[0..3.97 sigma]`) | Exact power-of-two dequant scale |
| Preconditioning | Both-side `RHT-128` (`su`, `sv` signs) + FP32 row RMS `rs` | Gaussianizes weight distributions before Viterbi search |
| Alignment | `N % 512 == 0`, `K % 256 == 0` | Maps directly onto 8 columns x 4 rows (`32` AIE2P compute tiles) |

## AIE2P `vldb.4x32` LUT Layout (`lut_vldb4x32.bin`, `16,384 B`)

The trained `[2048, 4]` `int8` magnitude codebook (`codebook_i8.npy`) is duplicated into paired 32-byte bank slices so AIE2P `vldb.4x32` executes conflict-free parallel lookups:

```text
lut[256 blocks, 2 bank_copies, 8 entries, 4 int8 bytes] = 16,384 bytes
```

## Unified Decode + Prefill Weight Slab (`weights_so4.bin`)

Every quantized `[N, K]` matrix is stored **once** in a single contiguous byte slab shared bit-identically by both decode (`M=1..8`) and prefill (`M=256/512`) AIE2P kernels:

```text
slab[col=8, np=N/512, burst_g=n_bursts, row_r=4, burst_kt, nh=2, kp=4, 192B]
```

where:
- `k_tiles = K / 64`, `q = k_tiles / 4`, `burst_kt` is the largest divisor of `q` in `{8, 6, 4, 2, 1}`, and `n_bursts = q / burst_kt`.
- Each `192 B` hardware pair holds two consecutive `8`-column slices (`kb0 = kt*8 + kp*2`, `kb1 = kb0 + 1`) across `32` output rows (`nh in {0, 1}`):
  - Bytes `0..63`: `b_even[64]` (low 8 bits of state ring for `kb0`)
  - Bytes `64..127`: `b_odd[64]` (low 8 bits of state ring for `kb1`)
  - Bytes `128..159`: `sgn_even[32]` (`256` little-endian sign bits for `kb0`, `4 x 64`-bit `8x8` tiles)
  - Bytes `160..191`: `sgn_odd[32]` (`256` little-endian sign bits for `kb1`)

Exact dequantization of any packed slab is implemented in `htr.xdna_so4.decode_so4_unified_slab()` and verified to `< 1e-4` FP32 error automatically on the first matrix of every quantization run.

## Checkpoint Files

| File | Description |
|---|---|
| `weights_so4.bin` | Concatenated unified AIE2P slabs for all quantized linear layers (and optional `lm_head`) |
| `manifest_so4.json` | Format metadata, model `config`, and per-matrix `{offset, nbytes, shape, rel_H}` |
| `params_so4.npz` | FP32 `su`, `sv`, `rs` per matrix plus layer norms, QK norms, conv weights, and attention gates |
| `embed_tokens.bf16.bin` | Raw BF16 token embedding table for zero-copy CPU lookup |
| `lut_vldb4x32.bin` | `16,384 B` AIE2P `vldb.4x32` LUT binary |
| `codebook_i8.npy` | `[2048, 4]` `int8` magnitude codebook |
| `omni_mm.safetensors` *(optional)* | Non-LLM multimodal weights (vision/audio encoders & projectors) when `--export-unified` is passed |

## CLI Usage

```bash
# Quantize an LFM3 or standard Transformer checkpoint to SO4-3.00 on CPU (zero GPU touch)
htr-quantize-xdna \
  --model /path/to/LFM3-1.7B \
  --out /path/to/LFM3-1.7B-HTR-SO4 \
  --calib /path/to/wiki.train.raw \
  --n-seq 16 --seq-len 256 --beta 0.5 \
  --export-unified
```

The C accelerator (`htr/csrc/htr_xdna_viterbi.c`) compiles automatically on first use via `gcc -O3 -march=native -fopenmp` (with AVX-512 fast paths on Zen 4/5 and a portable scalar/NumPy fallback everywhere else).

## Published Checkpoints

Pre-quantized `SO4-3.00` checkpoints ready for [`HawgAuto/htr-xdna-server`](https://github.com/HawgAuto/htr-xdna-server):

- [`hstolte/LFM3-1.7B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-1.7B-HTR-SO4)
- [`hstolte/LFM3-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/LFM3-Omni-2B-HTR-SO4)
- [`hstolte/d1-Omni-2B-HTR-SO4`](https://huggingface.co/hstolte/d1-Omni-2B-HTR-SO4)


## HTR-XDNA-SO4-5.00 (`5.000 BPW`, Backbone Upgrade)

`htr/xdna_so4_k5.py` + `htr/csrc/htr_so4_k5.c` extend the XDNA2 `L=11` `vldb.4x32` trellis format to **5.000 bits-per-weight** (`V=2`, `K_shift=8`, `T=64`, `S_CB=32.0`) while preserving the exact same `16 KiB` hardware LUT footprint (`[2048, 2]` zero-padded to `[2048, 4]`):

- **Wire format:** `2` rings per `kb` block (`256` weights = `128 B` states + `32 B` signs = `160 B`), `2` `kb` blocks per `kp` pair (`512` weights = `320 B`), `2,560 B` per `64x64` K-tile (`burst_kt` in `{4, 3, 2, 1}`).
- **Gaussian SQNR:** **`27.98 dB`** (~`13.8x` lower MSE than `SO4-3.00`), ideal for 100%-active dense backbones (`LFM3-1.7B`, `LFM3-Omni-2B`, `Qwen4-35B-A3B` backbone).
- **v4 Calibration Numerics:** `allow_tf32=False`, FP64 `cholesky_ex` with automatic FP64 `eigh` PSD guard, MaCa `2K/4K/8K` (`0.50/0.28/0.22`) dual-stream GPTAQ (`beta=0.5`), CurveTQ, QTIP tail-biting seam, and greedy Hessian-weighted FP32 row-scale refit.
