#!/usr/bin/env python3
"""Pack the exact 8,001,536-token MaCa 2K/4K/8K (0.50 / 0.28 / 0.22) locked ERNIE-5.5 v4
calibration dataset for deepseek-ai/DeepSeek-V4.1-Flash-1214.

Exact locked v4 domain mix:
  - 31.0% Pure-SOTA Multi-Turn Agentic (21.7% real frontier + 9.3% on-policy self-gen)
  - 19.0% Raw Polyglot Source Code + git diff (14.3% real raw + 4.8% on-policy code; ZERO chat tutorials!)
  - 18.5% Real Diverse Factual Prose (FineWeb-Edu>=4 + 1,500 Wikipedia; 100% REAL, NEVER self-gen!)
  - 10.0% Math / Reasoning (6.5% real + 3.5% on-policy <think> self-gen)
  -  8.0% Structured / Function Calling (100% real)
  -  8.0% Long Multi-Doc 4K/8K (5.6% real + 2.4% on-policy synthesis)
  -  5.4% Multilingual (ZH/JA/KO/DE/ES/FR/IT/PT; 100% real)
  -> ~20.0% total domain-selective on-policy self-gen (EOS + 8-gram loop guarded).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


EOS_ID = 1  # <｜end▁of▁sentence｜>


def slice_disjoint(items: list[str], a: float, b: float) -> list[str]:
    n = len(items)
    return items[int(n * a) : int(n * b)]


def tok_docs(tok: Tokenizer, docs: list[str], max_tokens: int) -> list[list[int]]:
    res = []
    tot = 0
    for d in docs:
        ids = tok.encode(d, add_special_tokens=False).ids
        if len(ids) < 32:
            continue
        if ids[-1] != EOS_ID:
            ids.append(EOS_ID)
        res.append(ids)
        tot += len(ids)
        if tot >= max_tokens:
            break
    return res


def pack_rows_up_to(tok: Tokenizer, docs: list[str], seq_len: int, n_rows: int) -> tuple[list[list[int]], int]:
    if n_rows <= 0 or not docs:
        return [], 0
    td = tok_docs(tok, docs, max_tokens=(n_rows + 8) * seq_len)
    buf: list[int] = []
    rows: list[list[int]] = []
    used = 0
    for ids in td:
        buf.extend(ids)
        used += 1
        while len(buf) >= seq_len and len(rows) < n_rows:
            rows.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(rows) >= n_rows:
            break
    return rows, used


def build_scale(
    tok: Tokenizer,
    specs: list[tuple[str, list[str], int, list[str] | None]],
    seq_len: int,
    rng: random.Random,
) -> tuple[np.ndarray, dict]:
    all_rows: list[list[int]] = []
    report: dict[str, dict] = {}
    for name, primary_docs, target_rows, fallback_docs in specs:
        if target_rows <= 0:
            continue
        rows, used = pack_rows_up_to(tok, primary_docs, seq_len, target_rows)
        fb_rows = 0
        if len(rows) < target_rows:
            rem = target_rows - len(rows)
            if fallback_docs is None:
                raise RuntimeError(f"Underflow in {name} @ {seq_len}: got {len(rows)}/{target_rows}")
            extra, _ = pack_rows_up_to(tok, fallback_docs, seq_len, rem)
            if len(extra) < rem:
                raise RuntimeError(f"Underflow even with fallback in {name} @ {seq_len}: got {len(rows)+len(extra)}/{target_rows}")
            rows.extend(extra)
            fb_rows = len(extra)
        all_rows.extend(rows)
        report[name] = {
            "rows": len(rows),
            "tokens": len(rows) * seq_len,
            "primary_rows": len(rows) - fb_rows,
            "fallback_rows": fb_rows,
            "docs_used": used,
        }
    rng.shuffle(all_rows)
    return np.asarray(all_rows, dtype=np.int32), report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack locked ERNIE-5.5 v4 8M MaCa dataset for DeepSeek-V4.1")
    ap.add_argument("--data-dir", required=True, help="Dir containing offpolicy_pools.json (+ selfgen_completions.jsonl.gz)")
    ap.add_argument("--tokenizer", required=True, help="Path to DeepSeek-V4.1 tokenizer.json (or dir)")
    ap.add_argument("--out-npz", default="", help="Output .npz path (default <data-dir>/calib_v4_8m_maca.npz)")
    ap.add_argument("--offpolicy-only", action="store_true", help="Pack without selfgen_completions.jsonl.gz (uses real fallback)")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    data = Path(args.data_dir)
    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = tok.get_vocab_size()
    assert tok.token_to_id("<｜end▁of▁sentence｜>") == EOS_ID

    pools = json.loads((data / "offpolicy_pools.json").read_text(encoding="utf-8"))
    for k in pools:
        rng.shuffle(pools[k])

    sg_by_dom: dict[str, list[str]] = {
        "agentic_selfgen": [],
        "code_selfgen": [],
        "reasoning_selfgen": [],
        "longdoc_selfgen": [],
    }
    sg_path = data / "selfgen_completions.jsonl.gz"
    if not args.offpolicy_only and sg_path.exists():
        with gzip.open(sg_path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["domain"] in sg_by_dom:
                    sg_by_dom[r["domain"]].append(r["text"])
        for k in sg_by_dom:
            rng.shuffle(sg_by_dom[k])
        print("[PACK] Loaded DS-V4.1 self-gen completions:", {k: len(v) for k, v in sg_by_dom.items()}, flush=True)
    else:
        print("[PACK] Packing off-policy-only fallback (no selfgen_completions.jsonl.gz)", flush=True)

    # Exact locked ERNIE-5.5 v4 row counts & disjoint pool splits across 2K / 4K / 8K
    specs_2k = [
        ("agentic_real",      slice_disjoint(pools["agentic_real"], 0.00, 0.48),          384, None),
        ("agentic_selfgen",   slice_disjoint(sg_by_dom["agentic_selfgen"], 0.00, 0.56),   200, slice_disjoint(pools["agentic_real"], 0.48, 0.55)),
        ("code_raw",          slice_disjoint(pools["code_raw"], 0.00, 0.50),              265, None),
        ("code_selfgen",      slice_disjoint(sg_by_dom["code_selfgen"], 0.00, 0.68),      122, slice_disjoint(pools["code_raw"], 0.50, 0.55)),
        ("factual_real",      slice_disjoint(pools["factual_real"], 0.00, 0.55),          401, None),
        ("math_real",         slice_disjoint(pools["math_real"], 0.00, 0.68),             170, None),
        ("reasoning_selfgen", slice_disjoint(sg_by_dom["reasoning_selfgen"], 0.00, 0.74), 101, slice_disjoint(pools["math_real"], 0.68, 0.75)),
        ("structured_real",   slice_disjoint(pools["structured_real"], 0.00, 0.55),       173, None),
        ("multilingual_real", slice_disjoint(pools["multilingual_real"], 0.00, 0.65),     137, None),
    ]
    specs_4k = [
        ("agentic_real",      slice_disjoint(pools["agentic_real"], 0.55, 0.78),          116, None),
        ("agentic_selfgen",   slice_disjoint(sg_by_dom["agentic_selfgen"], 0.56, 0.88),    62, slice_disjoint(pools["agentic_real"], 0.78, 0.82)),
        ("code_raw",          slice_disjoint(pools["code_raw"], 0.55, 0.80),               76, None),
        ("code_selfgen",      slice_disjoint(sg_by_dom["code_selfgen"], 0.68, 1.00),       32, slice_disjoint(pools["code_raw"], 0.80, 0.84)),
        ("factual_real",      slice_disjoint(pools["factual_real"], 0.55, 0.83),          105, None),
        ("math_real",         slice_disjoint(pools["math_real"], 0.75, 0.94),              42, None),
        ("reasoning_selfgen", slice_disjoint(sg_by_dom["reasoning_selfgen"], 0.74, 1.00),  18, slice_disjoint(pools["math_real"], 0.94, 1.00)),
        ("structured_real",   slice_disjoint(pools["structured_real"], 0.55, 0.85),        46, None),
        ("longdoc_real",      slice_disjoint(pools["longdoc_real"], 0.00, 0.25),           20, None),
        ("longdoc_selfgen",   slice_disjoint(sg_by_dom["longdoc_selfgen"], 0.00, 0.35),    15, slice_disjoint(pools["longdoc_real"], 0.25, 0.35)),
        ("multilingual_real", slice_disjoint(pools["multilingual_real"], 0.65, 0.83),      15, None),
    ]
    specs_8k = [
        ("agentic_real",      slice_disjoint(pools["agentic_real"], 0.82, 0.96),           58, None),
        ("agentic_selfgen",   slice_disjoint(sg_by_dom["agentic_selfgen"], 0.88, 1.00),    10, slice_disjoint(pools["agentic_real"], 0.96, 1.00)),
        ("code_raw",          slice_disjoint(pools["code_raw"], 0.84, 1.00),               35, None),
        ("factual_real",      slice_disjoint(pools["factual_real"], 0.83, 1.00),           28, None),
        ("structured_real",   slice_disjoint(pools["structured_real"], 0.85, 1.00),        12, None),
        ("longdoc_real",      slice_disjoint(pools["longdoc_real"], 0.35, 0.90),           45, None),
        ("longdoc_selfgen",   slice_disjoint(sg_by_dom["longdoc_selfgen"], 0.35, 1.00),    16, slice_disjoint(pools["longdoc_real"], 0.90, 1.00)),
        ("multilingual_real", slice_disjoint(pools["multilingual_real"], 0.83, 1.00),      11, None),
    ]

    s2k, r2k = build_scale(tok, specs_2k, 2048, rng)
    s4k, r4k = build_scale(tok, specs_4k, 4096, rng)
    s8k, r8k = build_scale(tok, specs_8k, 8192, rng)

    for nm, a in (("s2048", s2k), ("s4096", s4k), ("s8192", s8k)):
        assert a.min() >= 0 and a.max() < vocab_size, f"Token out of range in {nm}"

    out_npz = Path(args.out_npz) if args.out_npz else (data / "calib_v4_8m_maca.npz")
    np.savez(out_npz, s2048=s2k, s4096=s4k, s8192=s8k)

    flat = np.concatenate([s2k.ravel(), s4k.ravel(), s8k.ravel()])
    tot_tok = int(flat.size)
    dom_totals: dict[str, int] = {}
    selfgen_primary_tok = 0
    for rep in (r2k, r4k, r8k):
        for k, v in rep.items():
            dom_totals[k] = dom_totals.get(k, 0) + v["tokens"]
            if "selfgen" in k:
                selfgen_primary_tok += v["primary_rows"] * (v["tokens"] // max(v["rows"], 1))

    # Audit native DS-V4.1 special token hits (verifying official chat_template.jinja DSML + <think>)
    special_hits = {}
    for sname in ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"):
        tid = tok.token_to_id(sname)
        special_hits[sname] = {"id": tid, "count": int((flat == tid).sum())}

    manifest = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "recipe": "locked_ernie55_v4_8m_maca",
        "pack_file": out_npz.name,
        "pack_sha256": sha256_file(out_npz),
        "total_tokens": tot_tok,
        "scales": {
            "2048": {"rows": int(len(s2k)), "tokens": int(s2k.size), "weight": round(s2k.size / tot_tok, 4)},
            "4096": {"rows": int(len(s4k)), "tokens": int(s4k.size), "weight": round(s4k.size / tot_tok, 4)},
            "8192": {"rows": int(len(s8k)), "tokens": int(s8k.size), "weight": round(s8k.size / tot_tok, 4)},
        },
        "selfgen_true_tokens": selfgen_primary_tok,
        "selfgen_true_pct": round(100.0 * selfgen_primary_tok / tot_tok, 2),
        "domain_tokens": dom_totals,
        "domain_pct": {k: round(100.0 * v / tot_tok, 2) for k, v in dom_totals.items()},
        "native_dsv41_special_hits": special_hits,
        "detail": {"s2048": r2k, "s4096": r4k, "s8192": r8k},
    }
    mpath = out_npz.with_name(out_npz.stem + "_manifest.json")
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PACK] Saved {out_npz} ({tot_tok:,} tokens) in {time.perf_counter()-t0:.1f}s", flush=True)
    print("Native DS-V4.1 special hits:", {k: v["count"] for k, v in special_hits.items()}, flush=True)


if __name__ == "__main__":
    main()
