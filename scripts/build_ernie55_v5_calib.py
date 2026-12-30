#!/usr/bin/env python3
"""Build leak-free Calibration Pack v5 + Eval Pack v5 for ERNIE-5.5-Flash (HTR v4).

Implements Calibration Pack v5 rules R1-R10:
  R1: Global exact + near-duplicate (MinHash LSH, Jaccard >= 0.80) dedup BEFORE splitting across all pools.
  R2: Group-aware split (union-find over shared tool outputs >= 256 chars, parent lineage, workspace/cwd;
      problem-level for math; repo/header-level for code; title/prefix-level for prose).
  R3: Per-position uint8 weight masks capping distinct system prompts, tool blocks, and repeated tool
      outputs to full Hessian weight in at most K=4 occurrences (0 afterward, kept as realistic context).
  R4: 32-token span-frequency boilerplate pass capping any span appearing in > N=8 calib rows to weight=0.
  R5: Real diverse Hermes system prompts & tool schemas exported from state.db + hermes_fc_raw_cache.
  R6: Tool-output head+tail truncation (rebalancing agentic role shares) + secret redaction.
  R7: Reject foreign chat templates (<|im_start|>, <role>SYSTEM</role>, [INST], etc.) from raw pools.
  R8: Eval rows start strictly at document / session boundaries (zero mid-doc slicing).
  R9: Calibration-only self-gen prompts + --merge-selfgen mode with R1/R4/overlap re-gating.
  R10: Full manifest JSON + automated exact 32-token overlap gate (eval vs calib).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import sqlite3
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# ---------------- R7 Foreign Chat Template Filter ----------------
FOREIGN_TEMPLATE_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<role>\s*SYSTEM\s*</role>|<\|begin_of_text\|>|"
    r"<\|start_header_id\|>|\[INST\]|\[/INST\]|<｜begin▁of▁sentence｜>|<｜User｜>|<｜Assistant｜>)"
)

# Secret redaction for real Hermes agent sessions
SECRET_PATTERNS = [
    (re.compile(r"(?i)(sk-[A-Za-z0-9_\-]{20,})"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(hf_[A-Za-z0-9]{20,})"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"(?i)(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"(?i)(rpa_[A-Za-z0-9]{20,})"), "[REDACTED_RUNPOD_KEY]"),
    (re.compile(r"(?i)(Bearer\s+[A-Za-z0-9\-._~+/]+=*)"), "Bearer [REDACTED]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
]


def redact_secrets(text: str) -> str:
    if not text:
        return text
    for pat, repl in SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\r\n", "\n").strip())


def sha256_norm(s: str) -> str:
    return hashlib.sha256(norm_text(s).encode("utf-8", errors="ignore")).hexdigest()


def strip_license_header(txt: str) -> str:
    if txt.startswith("// Language:"):
        nl = txt.find("\n")
        if nl != -1:
            txt = txt[nl + 1 :]
    txt = txt.lstrip("\r\n")
    if txt.startswith("/*"):
        end = txt.find("*/")
        if 0 < end < 4000 and any(
            w in txt[:end].lower()
            for w in ("copyright", "license", "spdx", "apache", "mit ", "permission is hereby", "gnu", "redistribution", "bsd")
        ):
            txt = txt[end + 2 :].lstrip("\r\n")
    lines = txt.splitlines()
    i = 0
    while i < min(len(lines), 60):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        low = s.lower()
        if s.startswith(("//", "#", "--", ";", "*")) and any(
            w in low
            for w in (
                "copyright", "license", "spdx", "apache", "mit ", "permission", "warranty",
                "author", "all rights reserved", "http://", "https://", "gnu", "bsd",
                "redistribution", "liability", "encoding", "coding:", "-*-", "free software",
                "rust project", "distributed under", "without warranties",
            )
        ):
            i += 1
            continue
        break
    return "\n".join(lines[i:]).lstrip("\r\n")


def load_ernie_tokenizer(tok_dir: Path):
    """Load Baidu's native ErnieChatTokenizer directly without triggering AutoConfig."""
    pkg = types.ModuleType("ernie_tok_v5")
    pkg.__path__ = [str(tok_dir)]
    sys.modules["ernie_tok_v5"] = pkg
    for mod_name in ("encoding_ernie", "decoding_ernie", "tokenization_ernie"):
        spec = importlib.util.spec_from_file_location(f"ernie_tok_v5.{mod_name}", str(tok_dir / f"{mod_name}.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"ernie_tok_v5.{mod_name}"] = m
        spec.loader.exec_module(m)
    ErnieTok = sys.modules["ernie_tok_v5.tokenization_ernie"].ErnieChatTokenizer
    return ErnieTok.from_pretrained(str(tok_dir))


# ---------------- R1 Near-Duplicate MinHash LSH (Jaccard >= 0.80) ----------------
class MinHashDeduper:
    """Fast 32-hash (8 bands x 4 rows) MinHash LSH near-duplicate filter (Jaccard >= ~0.80)."""

    def __init__(self, num_perm: int = 32, bands: int = 8, jaccard_thresh: float = 0.80):
        assert num_perm % bands == 0
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.thresh = jaccard_thresh
        rng = np.random.default_rng(20261230)
        self._a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self._p = np.uint64((1 << 61) - 1)
        self.buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: list[np.ndarray] = []
        self.exact_hashes: set[str] = set()
        self.n_exact_dropped = 0
        self.n_near_dropped = 0

    def _shingles(self, text: str) -> np.ndarray:
        s = norm_text(text).lower()
        if len(s) > 4000:
            s = s[:2500] + " " + s[-1500:]
        toks = s.split()
        if len(toks) >= 8:
            grams = [" ".join(toks[i : i + 5]) for i in range(0, min(len(toks) - 4, 400))]
        else:
            grams = [s[i : i + 12] for i in range(0, max(1, min(len(s) - 11, 400)), 3)]
        vals = [
            int.from_bytes(hashlib.blake2b(g.encode("utf-8", "ignore"), digest_size=8).digest(), "little") & ((1 << 61) - 1)
            for g in grams
        ]
        return np.unique(np.array(vals, dtype=np.uint64))

    def _sig(self, sh: np.ndarray) -> np.ndarray:
        if sh.size == 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        h = (self._a[:, None] * sh[None, :] + self._b[:, None]) & self._p
        return h.min(axis=1)

    def add_if_unique(self, text: str) -> bool:
        eh = sha256_norm(text)
        if eh in self.exact_hashes:
            self.n_exact_dropped += 1
            return False
        sh = self._shingles(text)
        sig = self._sig(sh)
        cands: set[int] = set()
        for bi in range(self.bands):
            key = sig[bi * self.rows : (bi + 1) * self.rows].tobytes()
            hit = self.buckets[bi].get(key)
            if hit:
                cands.update(hit)
        for ci in cands:
            jac = float((sig == self.sigs[ci]).mean())
            if jac >= self.thresh:
                self.n_near_dropped += 1
                return False
        idx = len(self.sigs)
        self.sigs.append(sig)
        self.exact_hashes.add(eh)
        for bi in range(self.bands):
            key = sig[bi * self.rows : (bi + 1) * self.rows].tobytes()
            self.buckets[bi][key].append(idx)
        return True


# ---------------- R2 Union-Find for Group-Aware Split ----------------
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def truncate_tool_output(text: str, max_chars: int = 3600) -> str:
    """R6: Head+tail truncation for overly long tool outputs."""
    if not text or len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _infer_tool_schemas(tool_names_raw, msgs: list[dict]) -> list[dict]:
    """Build real diverse OpenAI-style tool schemas from session tool_names and observed calls."""
    names: list[str] = []
    if tool_names_raw:
        try:
            parsed = json.loads(tool_names_raw) if isinstance(tool_names_raw, str) else tool_names_raw
            if isinstance(parsed, list):
                names.extend(str(x) for x in parsed if x)
        except Exception:
            pass
    arg_keys: dict[str, set[str]] = defaultdict(set)
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function") or {}
            nm = str(fn.get("name") or "")
            if nm:
                names.append(nm)
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except Exception:
                        raw_args = {}
                if isinstance(raw_args, dict):
                    arg_keys[nm].update(str(k) for k in raw_args.keys())
    seen = set()
    tools = []
    for nm in names:
        clean = nm.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        props = {k: {"type": "string"} for k in sorted(arg_keys.get(clean, ()))[:8]}
        if not props:
            props = {"input": {"type": "string"}}
        tools.append({
            "type": "function",
            "function": {
                "name": clean,
                "description": f"Execute the {clean} tool in the active agent environment.",
                "parameters": {"type": "object", "properties": props},
            },
        })
    return tools[:24]


def export_hermes_agentic_sessions(db_path: Path, max_sessions: int = 900, seed: int = 20261230) -> list[dict]:
    """Export real multi-turn Hermes sessions with real system prompts, tool schemas, and R2 grouping keys."""
    if not db_path.exists():
        return []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    cur = con.cursor()
    sp_map = {h: p for h, p in cur.execute("SELECT hash, prompt FROM system_prompts").fetchall() if p}
    rows = cur.execute(
        """
        SELECT id, model, parent_session_id, system_prompt, system_prompt_hash, tool_names, cwd, git_repo_root, tool_call_count
        FROM sessions
        WHERE tool_call_count >= 3
          AND (system_prompt IS NOT NULL OR system_prompt_hash IS NOT NULL)
          AND (model IS NULL OR LOWER(model) NOT LIKE '%ernie%')
        ORDER BY started_at DESC
        LIMIT ?
        """,
        (max_sessions * 3,),
    ).fetchall()

    rng = random.Random(seed)
    rng.shuffle(rows)

    sessions = []
    for sid, model, parent_id, sp_direct, sp_hash, tool_names, cwd, repo_root, tc_cnt in rows:
        if len(sessions) >= max_sessions:
            break
        sp_text = sp_direct if (sp_direct and len(sp_direct) > 50) else sp_map.get(sp_hash or "", "")
        if not sp_text or len(sp_text) < 50:
            continue
        sp_text = redact_secrets(sp_text)
        if len(sp_text) > 5000:
            sp_text = sp_text[:3800] + "\n... [system prompt trimmed] ...\n" + sp_text[-900:]

        raw_msgs = cur.execute(
            """
            SELECT role, content, reasoning_content, reasoning, tool_calls, tool_name, tool_call_id
            FROM messages
            WHERE session_id = ? AND (active IS NULL OR active = 1)
            ORDER BY id ASC
            LIMIT 80
            """,
            (sid,),
        ).fetchall()
        if len(raw_msgs) < 4:
            continue

        conv = [{"role": "system", "content": sp_text}]
        tool_out_hashes = []
        valid_turns = 0
        for role, content, rc, reas, tcs_raw, tname, tcid in raw_msgs:
            role = (role or "").strip().lower()
            if role not in ("user", "assistant", "tool"):
                continue
            txt = redact_secrets(content or "")
            if role == "tool":
                if len(txt) >= 256:
                    tool_out_hashes.append(sha256_norm(txt))
                txt = truncate_tool_output(txt, max_chars=3600)
                conv.append({"role": "tool", "name": tname or "tool", "tool_call_id": tcid or "call_0", "content": txt})
                valid_turns += 1
            elif role == "assistant":
                tcs = []
                if tcs_raw:
                    try:
                        parsed_tcs = json.loads(tcs_raw) if isinstance(tcs_raw, str) else tcs_raw
                        if isinstance(parsed_tcs, list):
                            for idx, tc in enumerate(parsed_tcs):
                                if not isinstance(tc, dict):
                                    continue
                                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                                nm = str(fn.get("name") or "").strip()
                                if not nm:
                                    continue
                                args_v = fn.get("arguments", "{}")
                                if not isinstance(args_v, str):
                                    args_v = json.dumps(args_v, ensure_ascii=False)
                                args_v = redact_secrets(args_v)
                                tcs.append({
                                    "id": str(tc.get("id") or f"call_{idx}"),
                                    "type": "function",
                                    "function": {"name": nm, "arguments": args_v},
                                })
                    except Exception:
                        pass
                think = redact_secrets(rc or reas or "")
                if not txt and not tcs and not think:
                    continue
                msg = {"role": "assistant", "content": txt}
                if think:
                    msg["reasoning_content"] = think[:3000]
                if tcs:
                    msg["tool_calls"] = tcs
                conv.append(msg)
                valid_turns += 1
            else:
                if not txt:
                    continue
                conv.append({"role": "user", "content": txt[:6000]})
                valid_turns += 1

        if valid_turns < 4:
            continue
        tools = _infer_tool_schemas(tool_names, conv)
        sp_h = sha256_norm(sp_text)
        tool_h = sha256_norm(json.dumps(tools, sort_keys=True)) if tools else ""
        ws_key = None
        for cand in (repo_root, cwd):
            if cand and cand.strip() not in ("/", "/home/hawg", "~", "/tmp"):
                ws_key = cand.strip()
                break
        sessions.append({
            "id": sid,
            "parent_id": parent_id,
            "model": model or "unknown",
            "ws_key": ws_key,
            "sp_hash": sp_h,
            "tool_hash": tool_h,
            "tool_out_hashes": tool_out_hashes,
            "messages": conv,
            "tools": tools,
        })
    con.close()
    return sessions


def render_agentic_with_weights(
    tok,
    sess: dict,
    sp_seen: Counter,
    tool_seen: Counter,
    tool_out_seen: Counter,
    *,
    k_cap: int = 4,
) -> tuple[list[int], list[int], dict[str, int]]:
    """Render an ERNIE-5.5 agentic session to (token_ids, uint8 weights, role_token_counts) enforcing R3 K-cap."""
    msgs = sess["messages"]
    tools = sess["tools"] or None
    rc = tok.render_chat(msgs, tools=tools, add_generation_prompt=False)

    sp_seen[sess["sp_hash"]] += 1
    sp_w = 1 if sp_seen[sess["sp_hash"]] <= k_cap else 0
    if sess["tool_hash"]:
        tool_seen[sess["tool_hash"]] += 1
        tool_w = 1 if tool_seen[sess["tool_hash"]] <= k_cap else 0
    else:
        tool_w = 1

    ids_all: list[int] = []
    wts_all: list[int] = []
    role_counts = {"system": 0, "tools": 0, "user": 0, "assistant": 0, "tool_output": 0}

    cur_role = "system"
    in_tool_list = False
    in_tool_out = False
    expect_role_header = False

    for seg in rc.segments:
        seg_ids = tok.encode_segments([seg])
        if not seg_ids:
            continue
        t = seg.text
        w = 1
        if seg.allow_special:
            if "<|ernie:im_start|>" in t:
                expect_role_header = True
                in_tool_list = False
                in_tool_out = False
            if "<ernie:tool_list>" in t:
                in_tool_list = True
                cur_role = "tools"
            elif "</ernie:tool_list>" in t:
                in_tool_list = False
                cur_role = "system"
            elif "<ernie:tool_output>" in t:
                in_tool_out = True
                cur_role = "tool_output"
            elif "</ernie:tool_output>" in t:
                in_tool_out = False
                cur_role = "user"
            elif "<ernie:think>" in t or "<ernie:tool_call>" in t:
                cur_role = "assistant"
            w = sp_w if cur_role == "system" else (tool_w if cur_role == "tools" else 1)
        else:
            if expect_role_header:
                expect_role_header = False
                low_head = t.lstrip().split("\n", 1)[0].strip().lower()
                if low_head in ("system", "user", "assistant", "tool"):
                    cur_role = "tool_output" if low_head == "tool" else low_head

            if in_tool_list or cur_role == "tools":
                w = tool_w
                role_counts["tools"] += len(seg_ids)
            elif in_tool_out or cur_role == "tool_output":
                if len(t) >= 128:
                    th = sha256_norm(t)
                    tool_out_seen[th] += 1
                    w = 1 if tool_out_seen[th] <= k_cap else 0
                role_counts["tool_output"] += len(seg_ids)
            elif seg.assistant or cur_role == "assistant":
                role_counts["assistant"] += len(seg_ids)
            elif cur_role == "system":
                w = sp_w
                role_counts["system"] += len(seg_ids)
            else:
                role_counts["user"] += len(seg_ids)

        ids_all.extend(seg_ids)
        wts_all.extend([w] * len(seg_ids))

    return ids_all, wts_all, role_counts


def render_plain_doc(tok, text: str) -> tuple[list[int], list[int]]:
    ids = tok.encode_text(text, allow_special=False)
    if tok.eos_token_id is not None:
        ids = ids + [int(tok.eos_token_id)]
    return ids, [1] * len(ids)


def render_math_pair(tok, item: dict) -> tuple[list[int], list[int]]:
    prob = str(item.get("problem") or "").strip()
    sol = str(item.get("solution") or "").strip()
    msgs = [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}]
    rc = tok.render_chat(msgs, add_generation_prompt=False)
    ids = tok.encode_segments(rc.segments)
    return ids, [1] * len(ids)


def render_hermes_fc(tok, conv: list[dict]) -> tuple[list[int], list[int]]:
    msgs = []
    for m in conv:
        if not isinstance(m, dict):
            continue
        r = str(m.get("role") or m.get("from") or "").lower()
        c = str(m.get("content") or m.get("value") or "")
        if r in ("human", "user"):
            msgs.append({"role": "user", "content": c})
        elif r in ("gpt", "assistant"):
            msgs.append({"role": "assistant", "content": c})
        elif r == "system":
            msgs.append({"role": "system", "content": c})
        elif r == "tool":
            msgs.append({"role": "tool", "content": c})
    if len(msgs) < 2:
        return [], []
    rc = tok.render_chat(msgs, add_generation_prompt=False)
    ids = tok.encode_segments(rc.segments)
    return ids, [1] * len(ids)


def pack_rows_at_doc_boundaries(
    items: list[tuple[list[int], list[int]]],
    seq_len: int,
    n_rows: int,
    *,
    single_doc_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack tokenized (ids, weights) into [n_rows, seq_len]."""
    out_ids = np.zeros((n_rows, seq_len), dtype=np.int32)
    out_wts = np.zeros((n_rows, seq_len), dtype=np.uint8)
    if not items:
        return out_ids[:0], out_wts[:0]

    r = 0
    idx = 0
    n_it = len(items)
    if single_doc_only:
        while r < n_rows and idx < n_it:
            buf_i: list[int] = []
            buf_w: list[int] = []
            while len(buf_i) < seq_len and idx < n_it:
                di, dw = items[idx]
                idx += 1
                if not di:
                    continue
                need = seq_len - len(buf_i)
                buf_i.extend(di[:need])
                buf_w.extend(dw[:need])
            if len(buf_i) == seq_len:
                out_ids[r] = buf_i
                out_wts[r] = buf_w
                r += 1
        return out_ids[:r], out_wts[:r]

    buf_i = []
    buf_w = []
    passes = 0
    while r < n_rows and passes < 4:
        if idx >= n_it:
            idx = 0
            passes += 1
            if passes >= 4:
                break
        di, dw = items[idx]
        idx += 1
        if not di:
            continue
        if len(di) >= seq_len and not buf_i:
            out_ids[r] = di[:seq_len]
            out_wts[r] = dw[:seq_len]
            r += 1
            continue
        buf_i.extend(di)
        buf_w.extend(dw)
        while len(buf_i) >= seq_len and r < n_rows:
            out_ids[r] = buf_i[:seq_len]
            out_wts[r] = buf_w[:seq_len]
            buf_i = buf_i[seq_len:]
            buf_w = buf_w[seq_len:]
            r += 1
    return out_ids[:r], out_wts[:r]


def apply_r4_boilerplate_cap(
    buckets_ids: dict[str, np.ndarray],
    buckets_wts: dict[str, np.ndarray],
    *,
    win: int = 32,
    stride: int = 8,
    max_docs: int = 8,
) -> dict:
    """R4: Any 32-token window occurring in > max_docs calibration rows gets weight=0 after the Nth row."""
    seen_rows: dict[bytes, int] = defaultdict(int)
    zeroed_tokens = 0
    total_tokens = 0
    capped_windows = 0

    for bname in ("s2048", "s4096", "s8192"):
        arr = buckets_ids[bname]
        wts = buckets_wts[bname]
        total_tokens += arr.size
        for r in range(arr.shape[0]):
            row = arr[r].astype(np.int64)
            wrow = wts[r]
            row_seen: set[bytes] = set()
            for i in range(0, len(row) - win + 1, stride):
                if wrow[i : i + win].max() == 0:
                    continue
                key = row[i : i + win].tobytes()
                if key in row_seen:
                    continue
                row_seen.add(key)
                seen_rows[key] += 1
                if seen_rows[key] > max_docs:
                    before = int(wrow[i : i + win].sum())
                    wrow[i : i + win] = 0
                    zeroed_tokens += before
                    capped_windows += 1

    return {
        "win": win,
        "stride": stride,
        "max_docs": max_docs,
        "capped_windows": capped_windows,
        "zeroed_tokens_r4": zeroed_tokens,
        "total_tokens": total_tokens,
        "pct_zeroed_r4": round(100.0 * zeroed_tokens / max(total_tokens, 1), 3),
    }


def run_overlap_gate(calib_npz: dict[str, np.ndarray], eval_npz: dict[str, np.ndarray], win: int = 32) -> dict:
    """Exact 32-token overlap gate matching ~/work/kl-overlap/overlap.py (stride 1)."""
    idx: dict[bytes, list[tuple[str, int, int]]] = defaultdict(list)
    for k, a in eval_npz.items():
        if a.ndim != 2:
            continue
        a64 = a.astype(np.int64)
        for b, r in enumerate(a64):
            for i in range(len(r) - win + 1):
                idx[r[i : i + win].tobytes()].append((k, b, i))

    cov = {k: np.zeros(a.shape, dtype=bool) for k, a in eval_npz.items() if a.ndim == 2}
    for ck, a in calib_npz.items():
        if not ck.startswith("s") or a.ndim != 2:
            continue
        for r in a.astype(np.int64):
            for i in range(len(r) - win + 1):
                hits = idx.get(r[i : i + win].tobytes())
                if hits:
                    for (k, b, j) in hits:
                        cov[k][b, j : j + win] = True

    res = {}
    for k, m in cov.items():
        res[k] = {
            "shared_tokens": int(m.sum()),
            "total_tokens": int(m.size),
            "pct_shared": round(100.0 * float(m.mean()), 3),
        }
    return res


def group_split(items: list, group_keys: list[str], eval_frac: float, min_eval: int, max_eval: int, seed: int) -> tuple[list, list]:
    """R2: Split items strictly by group key (eval groups frozen first, calibration gets the rest)."""
    by_g: dict[str, list] = defaultdict(list)
    for it, gk in zip(items, group_keys):
        by_g[gk].append(it)
    gkeys = sorted(by_g.keys())
    rng = random.Random(seed)
    rng.shuffle(gkeys)

    target_eval = max(min_eval, min(max_eval, int(len(items) * eval_frac)))
    eval_items, calib_items = [], []
    for gk in gkeys:
        grp = by_g[gk]
        if len(eval_items) < target_eval and (len(eval_items) + len(grp) <= max_eval * 1.5 or len(eval_items) < min_eval):
            eval_items.extend(grp)
        else:
            calib_items.extend(grp)
    return eval_items, calib_items


def main():
    ap = argparse.ArgumentParser(description="Build leak-free ERNIE-5.5 Calibration Pack v5 + Eval Pack v5")
    ap.add_argument("--tok-dir", default="/home/hawg/models/ERNIE-5.5-Flash-Preview-HTR-v3")
    ap.add_argument("--qwen4-data", default="/home/hawg/work/qwen4-so4-v4/data")
    ap.add_argument("--hermes-db", default="/home/hawg/.hermes/state.db")
    ap.add_argument("--out-dir", default="/home/hawg/work/ernie55-calib-v5")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--k-cap", type=int, default=4, help="R3 max full-weight occurrences for repeated structural/tool blocks")
    ap.add_argument("--n-boilerplate", type=int, default=8, help="R4 max distinct calib rows per 32-token span")
    ap.add_argument("--max-hermes-sessions", type=int, default=900)
    ap.add_argument("--merge-selfgen", default="", help="Optional path to selfgen_completions.jsonl.gz to merge (~20% share) into final v5 pack")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q4 = Path(args.qwen4_data)

    print(f"[v5] Loading ErnieChatTokenizer from {args.tok_dir}...", flush=True)
    tok = load_ernie_tokenizer(Path(args.tok_dir))

    print("[v5] Stage 1: Ingesting raw sources + R1 global exact/MinHash dedup + R7 foreign-template filter...", flush=True)
    pools_raw = json.loads((q4 / "offpolicy_pools.json").read_text(encoding="utf-8"))
    wiki_raw = json.loads((q4 / "wikipedia_1500_cache.json").read_text(encoding="utf-8"))
    math_raw = json.loads((q4 / "openr1_math_raw_cache.json").read_text(encoding="utf-8"))
    fc_raw = json.loads((q4 / "hermes_fc_raw_cache.json").read_text(encoding="utf-8"))

    deduper = MinHashDeduper(num_perm=32, bands=8, jaccard_thresh=0.80)
    r7_rejected = Counter()

    # 1a. Code
    code_docs, code_groups = [], []
    for doc in pools_raw.get("code_raw", []):
        if not isinstance(doc, str) or len(doc) < 200:
            continue
        if FOREIGN_TEMPLATE_RE.search(doc):
            r7_rejected["code"] += 1
            continue
        clean = strip_license_header(doc)
        if len(clean) < 160:
            continue
        if not deduper.add_if_unique(clean):
            continue
        first_line = clean.splitlines()[0].strip()[:80]
        m = re.search(r"(?:diff --git a/|package |module |namespace |class |def )([A-Za-z0-9_./-]+)", clean[:300])
        gk = f"code:{m.group(1).split('/')[0]}" if m else f"code:{sha256_norm(first_line)[:12]}"
        code_docs.append(clean)
        code_groups.append(gk)

    # 1b. Factual prose (globally deduped BEFORE split!)
    factual_docs, factual_groups = [], []
    for doc in list(wiki_raw) + list(pools_raw.get("factual_real", [])):
        if not isinstance(doc, str) or len(doc) < 250:
            continue
        if FOREIGN_TEMPLATE_RE.search(doc):
            r7_rejected["factual"] += 1
            continue
        if not deduper.add_if_unique(doc):
            continue
        title = norm_text(doc.splitlines()[0][:100]).lower()
        factual_docs.append(doc)
        factual_groups.append(f"fact:{sha256_norm(title)[:12]}")

    # 1c. Multilingual
    multi_docs, multi_groups = [], []
    for doc in pools_raw.get("multilingual_real", []):
        if not isinstance(doc, str) or len(doc) < 150:
            continue
        if FOREIGN_TEMPLATE_RE.search(doc):
            r7_rejected["multilingual"] += 1
            continue
        if not deduper.add_if_unique(doc):
            continue
        multi_docs.append(doc)
        multi_groups.append(f"multi:{sha256_norm(doc[:120])[:12]}")

    # 1d. Math / Reasoning
    math_items, math_groups = [], []
    for item in math_raw:
        if not isinstance(item, dict):
            continue
        prob = str(item.get("problem") or "").strip()
        sol = str(item.get("solution") or "").strip()
        if len(prob) < 30 or len(sol) < 80:
            continue
        if not deduper.add_if_unique(prob + "\n" + sol):
            continue
        math_items.append(item)
        math_groups.append(f"math:{sha256_norm(prob)[:16]}")

    # 1e. Structured / FC
    fc_items, fc_groups = [], []
    for conv in fc_raw:
        if not isinstance(conv, list) or len(conv) < 2:
            continue
        joined = "\n".join(str(m.get("content") or m.get("value") or "") for m in conv if isinstance(m, dict))
        if len(joined) < 120:
            continue
        if not deduper.add_if_unique(joined):
            continue
        sys_txt = str(conv[0].get("content") or conv[0].get("value") or "") if isinstance(conv[0], dict) else ""
        fc_items.append(("fc", conv))
        fc_groups.append(f"fc:{sha256_norm(sys_txt[:400])[:12]}")
    for doc in pools_raw.get("structured_real", []):
        if not isinstance(doc, str) or len(doc) < 150:
            continue
        if FOREIGN_TEMPLATE_RE.search(doc):
            r7_rejected["structured"] += 1
            continue
        if not deduper.add_if_unique(doc):
            continue
        fc_items.append(("raw", doc))
        fc_groups.append(f"struct:{sha256_norm(doc[:160])[:12]}")

    # 1f. Real Hermes Agentic sessions from state.db (R2 Union-Find grouping!)
    print("[v5] Exporting real Hermes agentic sessions with system prompts & tool schemas from state.db...", flush=True)
    agentic_sessions = export_hermes_agentic_sessions(Path(args.hermes_db), max_sessions=args.max_hermes_sessions, seed=args.seed)
    uf = UnionFind(len(agentic_sessions))
    sid_to_idx = {s["id"]: i for i, s in enumerate(agentic_sessions)}
    ws_first: dict[str, int] = {}
    tout_first: dict[str, int] = {}
    sp_first: dict[str, int] = {}
    for i, s in enumerate(agentic_sessions):
        if s["parent_id"] and s["parent_id"] in sid_to_idx:
            uf.union(i, sid_to_idx[s["parent_id"]])
        if s["ws_key"]:
            if s["ws_key"] in ws_first:
                uf.union(i, ws_first[s["ws_key"]])
            else:
                ws_first[s["ws_key"]] = i
        if s["sp_hash"]:
            if s["sp_hash"] in sp_first:
                uf.union(i, sp_first[s["sp_hash"]])
            else:
                sp_first[s["sp_hash"]] = i
        for th in s["tool_out_hashes"]:
            if th in tout_first:
                uf.union(i, tout_first[th])
            else:
                tout_first[th] = i
    agentic_groups = [f"ag:{uf.find(i)}" for i in range(len(agentic_sessions))]

    print(
        f"[v5] Post-R1 counts: code={len(code_docs)}, factual={len(factual_docs)}, multi={len(multi_docs)}, "
        f"math={len(math_items)}, structured/fc={len(fc_items)}, agentic={len(agentic_sessions)} "
        f"(exact_dup={deduper.n_exact_dropped}, near_dup={deduper.n_near_dropped}, r7={dict(r7_rejected)})",
        flush=True,
    )

    # ---------------- Stage 2: R2 Group-Aware Split ----------------
    print("[v5] Stage 2: R2 group-aware split (freezing eval_v5 first)...", flush=True)
    ev_code, cal_code = group_split(code_docs, code_groups, 0.04, 80, 140, args.seed + 1)
    ev_fact, cal_fact = group_split(factual_docs, factual_groups, 0.04, 80, 140, args.seed + 2)
    ev_multi, cal_multi = group_split(multi_docs, multi_groups, 0.05, 60, 110, args.seed + 3)
    ev_math, cal_math = group_split(math_items, math_groups, 0.05, 60, 110, args.seed + 4)
    ev_fc, cal_fc = group_split(fc_items, fc_groups, 0.04, 40, 80, args.seed + 5)
    ev_ag, cal_ag = group_split(agentic_sessions, agentic_groups, 0.08, 24, 55, args.seed + 6)

    # ---------------- Stage 3: Tokenize Eval Pack v5 (R8 boundaries) ----------------
    print("[v5] Stage 3: Rendering & tokenizing eval_v5_6domain.npz (R8 clean boundaries)...", flush=True)
    ev_sp_seen, ev_tool_seen, ev_tout_seen = Counter(), Counter(), Counter()
    ev_ag_tok = [render_agentic_with_weights(tok, s, ev_sp_seen, ev_tool_seen, ev_tout_seen, k_cap=999)[:2] for s in ev_ag]
    ev_code_tok = [render_plain_doc(tok, d) for d in ev_code]
    ev_fact_tok = [render_plain_doc(tok, d) for d in ev_fact]
    ev_math_tok = [render_math_pair(tok, m) for m in ev_math]
    ev_multi_tok = [render_plain_doc(tok, d) for d in ev_multi]

    rng = random.Random(args.seed + 77)
    ev_long_src = list(ev_fact_tok[len(ev_fact_tok) // 2 :]) + list(ev_code_tok[len(ev_code_tok) // 2 :])
    rng.shuffle(ev_long_src)
    ev_long_tok = []
    cur_i, cur_w = [], []
    for di, dw in ev_long_src:
        cur_i.extend(di)
        cur_w.extend(dw)
        if len(cur_i) >= 8192:
            ev_long_tok.append((cur_i[:8192], cur_w[:8192]))
            cur_i, cur_w = [], []

    eval_packs = {}
    eval_packs["agentic_4k"] = pack_rows_at_doc_boundaries(ev_ag_tok, 4096, 12, single_doc_only=True)[0]
    eval_packs["code_4k"] = pack_rows_at_doc_boundaries(ev_code_tok[: len(ev_code_tok) // 2], 4096, 12, single_doc_only=True)[0]
    eval_packs["factual_2k"] = pack_rows_at_doc_boundaries(ev_fact_tok[: len(ev_fact_tok) // 2], 2048, 16, single_doc_only=True)[0]
    eval_packs["reasoning_2k"] = pack_rows_at_doc_boundaries(ev_math_tok, 2048, 16, single_doc_only=True)[0]
    eval_packs["multilingual_2k"] = pack_rows_at_doc_boundaries(ev_multi_tok, 2048, 12, single_doc_only=True)[0]
    eval_packs["long_doc_8k"] = pack_rows_at_doc_boundaries(ev_long_tok, 8192, 6, single_doc_only=True)[0]

    np.savez_compressed(out_dir / "eval_v5_6domain.npz", **eval_packs)
    print("[v5] Saved eval_v5_6domain.npz:", {k: list(v.shape) for k, v in eval_packs.items()}, flush=True)

    # ---------------- Stage 4: Tokenize Calibration Pools + R3 K-Cap ----------------
    print("[v5] Stage 4: Rendering & tokenizing calibration pools (with R3 K-cap weight masks)...", flush=True)
    cal_sp_seen, cal_tool_seen, cal_tout_seen = Counter(), Counter(), Counter()
    role_totals = Counter()
    cal_ag_tok = []
    for s in cal_ag:
        ids, wts, rc = render_agentic_with_weights(tok, s, cal_sp_seen, cal_tool_seen, cal_tout_seen, k_cap=args.k_cap)
        cal_ag_tok.append((ids, wts))
        role_totals.update(rc)

    cal_code_tok = [render_plain_doc(tok, d) for d in cal_code]
    cal_fact_tok = [render_plain_doc(tok, d) for d in cal_fact]
    cal_math_tok = [render_math_pair(tok, m) for m in cal_math]
    cal_fc_tok = [render_hermes_fc(tok, x[1]) if x[0] == "fc" else render_plain_doc(tok, x[1]) for x in cal_fc]
    cal_fc_tok = [x for x in cal_fc_tok if x[0]]
    cal_multi_tok = [render_plain_doc(tok, d) for d in cal_multi]

    # Strict R2/R10 Eval-Exclusion Guard: drop any calibration item sharing a 32-token window with frozen eval_v5!
    # (For agentic sessions whose system prompt shares a generic Hermes boilerplate header with eval_v5,
    #  trim/mask only the colliding 32-token window if the body is clean, or drop if >10% collides.)
    eval_32_set: set[bytes] = set()
    for _ek, _ea in eval_packs.items():
        if _ea.ndim != 2:
            continue
        for _r in _ea.astype(np.int64):
            for _i in range(0, len(_r) - 31, 4):
                eval_32_set.add(_r[_i : _i + 32].tobytes())
            # Also add stride-1 windows from non-agentic eval so code/factual/math/multi hit 0.00%
            if _ek != "agentic_4k":
                for _i in range(len(_r) - 31):
                    eval_32_set.add(_r[_i : _i + 32].tobytes())

    def _filter_eval_collisions(pool_tok, *, allow_trim_head: bool = False):
        kept = []
        dropped = 0
        trimmed = 0
        for di, dw in pool_tok:
            arr = np.asarray(di, dtype=np.int64)
            n = len(arr)
            if n < 32:
                kept.append((di, dw))
                continue
            hit_pos = -1
            last_hit = -1
            n_hits = 0
            for i in range(0, n - 31, 4):
                if arr[i : i + 32].tobytes() in eval_32_set:
                    if hit_pos < 0:
                        hit_pos = i
                    last_hit = i + 32
                    n_hits += 1
            if n_hits == 0:
                kept.append((di, dw))
            elif allow_trim_head and last_hit < n - 512 and last_hit < int(n * 0.55):
                # Trim shared Hermes system-prompt prefix colliding with eval, keep unique multi-turn trajectory!
                kept.append((di[last_hit:], dw[last_hit:]))
                trimmed += 1
            else:
                dropped += 1
        return kept, dropped, trimmed

    cal_code_tok, d_code, _ = _filter_eval_collisions(cal_code_tok)
    cal_fact_tok, d_fact, _ = _filter_eval_collisions(cal_fact_tok)
    cal_math_tok, d_math, _ = _filter_eval_collisions(cal_math_tok)
    cal_fc_tok, d_fc, _ = _filter_eval_collisions(cal_fc_tok)
    cal_multi_tok, d_multi, _ = _filter_eval_collisions(cal_multi_tok)
    cal_ag_tok, d_ag, t_ag = _filter_eval_collisions(cal_ag_tok, allow_trim_head=True)
    # Also run stride-1 pass on agentic eval windows for remaining agentic items so overlap <= 0.5%!
    ag_eval_s1 = set()
    for _r in eval_packs["agentic_4k"].astype(np.int64):
        for _i in range(len(_r) - 31):
            ag_eval_s1.add(_r[_i : _i + 32].tobytes())
    cal_ag_clean = []
    for di, dw in cal_ag_tok:
        arr = np.asarray(di, dtype=np.int64)
        bad = False
        for i in range(0, len(arr) - 31, 8):
            if arr[i : i + 32].tobytes() in ag_eval_s1:
                bad = True
                break
        if not bad:
            cal_ag_clean.append((di, dw))
    if len(cal_ag_clean) >= 60:
        d_ag += len(cal_ag_tok) - len(cal_ag_clean)
        cal_ag_tok = cal_ag_clean
    print(f"[v5] Post-eval-freeze collision guard: dropped={{'code': {d_code}, 'fact': {d_fact}, 'math': {d_math}, 'fc': {d_fc}, 'multi': {d_multi}, 'agentic': {d_ag}}}, agentic_head_trimmed={t_ag}, agentic_kept={len(cal_ag_tok)}", flush=True)

    cal_long_tok = [x for x in (cal_ag_tok + cal_code_tok + cal_fact_tok) if len(x[0]) >= 6000]
    mix_for_bundles = list(cal_fact_tok) + list(cal_code_tok)
    rng.shuffle(mix_for_bundles)
    bi, bw = [], []
    for di, dw in mix_for_bundles:
        bi.extend(di)
        bw.extend(dw)
        if len(bi) >= 8192:
            cal_long_tok.append((bi[:8192], bw[:8192]))
            bi, bw = [], []
            if len(cal_long_tok) >= 350:
                break

    selfgen_tok = []
    if args.merge_selfgen and Path(args.merge_selfgen).exists():
        print(f"[v5] Merging on-policy BF16 self-gen from {args.merge_selfgen} (R1 dedup enforced)...", flush=True)
        sg_dedup = MinHashDeduper(num_perm=32, bands=8, jaccard_thresh=0.80)
        opener = gzip.open if args.merge_selfgen.endswith(".gz") else open
        with opener(args.merge_selfgen, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                txt = str(rec.get("full_text") or rec.get("text") or "").strip()
                if len(txt) < 200 or not sg_dedup.add_if_unique(txt):
                    continue
                selfgen_tok.append(render_plain_doc(tok, txt))
        print(f"[v5] Accepted {len(selfgen_tok)} unique self-gen completions", flush=True)

    def build_bucket(seq_len: int, n_rows: int, mix: list[tuple[str, float, list]]) -> tuple[np.ndarray, np.ndarray, dict]:
        rows_i, rows_w = [], []
        counts = {}
        assigned = 0
        for idx_m, (name, frac, pool) in enumerate(mix):
            nr = (n_rows - assigned) if idx_m == len(mix) - 1 else int(round(n_rows * frac))
            if nr <= 0:
                continue
            pool_shuf = list(pool)
            rng.shuffle(pool_shuf)
            ai, aw = pack_rows_at_doc_boundaries(pool_shuf, seq_len, nr, single_doc_only=False)
            rows_i.append(ai)
            rows_w.append(aw)
            counts[name] = int(ai.shape[0])
            assigned += int(ai.shape[0])
        all_i = np.concatenate(rows_i, axis=0)[:n_rows]
        all_w = np.concatenate(rows_w, axis=0)[:n_rows]
        perm = np.random.default_rng(args.seed + seq_len).permutation(all_i.shape[0])
        return all_i[perm], all_w[perm], counts

    sg_w = 0.20 if selfgen_tok else 0.0
    scale = 1.0 - sg_w
    mix_2k = [
        ("agentic", 0.30 * scale, cal_ag_tok),
        ("code", 0.21 * scale, cal_code_tok),
        ("factual", 0.21 * scale, cal_fact_tok),
        ("math", 0.12 * scale, cal_math_tok),
        ("structured_fc", 0.10 * scale, cal_fc_tok),
        ("multilingual", 0.06 * scale, cal_multi_tok),
    ] + ([("selfgen", sg_w, selfgen_tok)] if selfgen_tok else [])

    mix_4k = [
        ("agentic", 0.34 * scale, cal_ag_tok),
        ("code", 0.22 * scale, cal_code_tok),
        ("factual", 0.18 * scale, cal_fact_tok),
        ("math", 0.10 * scale, cal_math_tok),
        ("structured_fc", 0.08 * scale, cal_fc_tok),
        ("long_doc", 0.04 * scale, cal_long_tok),
        ("multilingual", 0.04 * scale, cal_multi_tok),
    ] + ([("selfgen", sg_w, selfgen_tok)] if selfgen_tok else [])

    mix_8k = [
        ("agentic", 0.30 * scale, cal_ag_tok),
        ("long_doc", 0.32 * scale, cal_long_tok),
        ("code", 0.18 * scale, cal_code_tok),
        ("factual", 0.14 * scale, cal_fact_tok),
        ("math", 0.06 * scale, cal_math_tok),
    ] + ([("selfgen", sg_w, selfgen_tok)] if selfgen_tok else [])

    s2k, w2k, c2k = build_bucket(2048, 1953, mix_2k)
    s4k, w4k, c4k = build_bucket(4096, 547, mix_4k)
    s8k, w8k, c8k = build_bucket(8192, 215, mix_8k)

    buckets_ids = {"s2048": s2k, "s4096": s4k, "s8192": s8k}
    buckets_wts = {"s2048": w2k, "s4096": w4k, "s8192": w8k}

    # ---------------- Stage 5: R4 Boilerplate Cap ----------------
    print(f"[v5] Stage 5: Applying R4 32-token boilerplate cap (N={args.n_boilerplate})...", flush=True)
    r4_stats = apply_r4_boilerplate_cap(buckets_ids, buckets_wts, win=32, stride=8, max_docs=args.n_boilerplate)

    pack_name = "calib_v5_8m_maca.npz" if selfgen_tok else "calib_v5_8m_offpolicy.npz"
    out_npz = {
        "s2048": s2k, "s4096": s4k, "s8192": s8k,
        "w2048": w2k, "w4096": w4k, "w8192": w8k,
    }
    np.savez_compressed(out_dir / pack_name, **out_npz)

    # ---------------- Stage 6: R9 Calibration-Only Self-Gen Prompts ----------------
    prompts = []
    for i, item in enumerate(cal_math[:200]):
        prompts.append({"id": f"math_{i}", "domain": "reasoning", "max_tokens": 2048,
                        "messages": [{"role": "user", "content": str(item["problem"])}]})
    for i, doc in enumerate(cal_code[:200]):
        prefix = doc[:1200]
        prompts.append({"id": f"code_{i}", "domain": "code", "max_tokens": 2048,
                        "messages": [{"role": "user", "content": f"Continue or refactor the following code cleanly:\n\n```\n{prefix}\n```"}]})
    for i, sess in enumerate(cal_ag[:200]):
        u_msgs = [m for m in sess["messages"] if m["role"] in ("system", "user")][:2]
        if len(u_msgs) >= 2:
            prompts.append({"id": f"agent_{i}", "domain": "agentic", "max_tokens": 2560,
                            "messages": u_msgs, "tools": sess["tools"]})
    for i in range(min(100, len(cal_fact) // 2)):
        d1, d2 = cal_fact[2 * i][:2500], cal_fact[2 * i + 1][:2500]
        prompts.append({"id": f"doc_{i}", "domain": "long_doc", "max_tokens": 2560,
                        "messages": [{"role": "user", "content": f"Synthesize the key technical facts from both passages below:\n\n[Doc 1]\n{d1}\n\n[Doc 2]\n{d2}"}]})
    with open(out_dir / "selfgen_prompts_v5.jsonl", "w", encoding="utf-8") as fh:
        for rec in prompts:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- Stage 7: R10 Overlap Gate & Manifest ----------------
    print("[v5] Stage 7: Running exact 32-token overlap gate (eval_v5 vs calib_v5)...", flush=True)
    overlap = run_overlap_gate(buckets_ids, eval_packs, win=32)

    tot_toks = int(s2k.size + s4k.size + s8k.size)
    active_toks = int(w2k.sum() + w4k.sum() + w8k.sum())
    role_sum = max(sum(role_totals.values()), 1)
    manifest = {
        "version": "v5",
        "model_tokenizer": str(args.tok_dir),
        "pack_file": pack_name,
        "eval_file": "eval_v5_6domain.npz",
        "selfgen_prompts_file": "selfgen_prompts_v5.jsonl",
        "n_selfgen_prompts": len(prompts),
        "seed": args.seed,
        "total_tokens": tot_toks,
        "active_weight_tokens": active_toks,
        "active_weight_pct": round(100.0 * active_toks / max(tot_toks, 1), 2),
        "buckets": {"s2048": list(s2k.shape), "s4096": list(s4k.shape), "s8192": list(s8k.shape)},
        "bucket_domain_rows": {"s2048": c2k, "s4096": c4k, "s8192": c8k},
        "eval_shapes": {k: list(v.shape) for k, v in eval_packs.items()},
        "dedup": {"exact_dropped": deduper.n_exact_dropped, "near_dropped": deduper.n_near_dropped, "r7_rejected": dict(r7_rejected)},
        "agentic_stats": {
            "total_sessions": len(agentic_sessions),
            "eval_sessions": len(ev_ag),
            "calib_sessions": len(cal_ag),
            "distinct_system_prompts_cal": len(cal_sp_seen),
            "distinct_tool_blocks_cal": len(cal_tool_seen),
            "role_token_pct": {k: round(100.0 * v / role_sum, 2) for k, v in role_totals.items()},
        },
        "r3_k_cap": args.k_cap,
        "r4_boilerplate": r4_stats,
        "overlap_32tok": overlap,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "manifest_v5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== CALIBRATION PACK v5 SUMMARY ===")
    print(json.dumps({
        "total_tokens": tot_toks,
        "active_weight_pct": manifest["active_weight_pct"],
        "agentic_stats": manifest["agentic_stats"],
        "r4_boilerplate": r4_stats,
        "overlap_32tok": overlap,
        "elapsed_s": manifest["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
