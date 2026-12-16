#!/usr/bin/env python3
"""Prepare all locked ERNIE-5.5 v4 off-policy calibration pools, strictly disjoint 6-domain
held-out eval set (196,608 tokens), and domain-selective on-policy self-gen prompt batch
(~3,600 prompts targeting ~1.60M clean EOS+8-gram-guarded tokens = ~20% of 8.0M)
for deepseek-ai/DeepSeek-V4.1-Flash-1214 using its OFFICIAL chat_template.jinja.

Locked ERNIE-5.5 v4 rules enforced strictly:
  - Pure-SOTA multi-turn agentic traces ONLY (agentic_sota_combined.jsonl) rendered via DS-V4.1 chat_template.jinja
  - Raw polyglot source code (Python/Rust/C++/C/TS/JS/Go/Shell/SQL) + real git diff patches ONLY
    (ZERO CodeFeedback/Magicoder chat tutorials, ZERO synthetic headers or license comment walls)
  - Real diverse factual prose (FineWeb-Edu>=4 + 1,500 diverse Wikipedia articles; NEVER self-generated)
  - Math/Reasoning (OpenR1-Math + exlr8/reasoning), Structured/FC (Hermes-FC + exlr8/structured)
  - Long Multi-Doc 4K/8K, Multilingual (ZH/JA/KO/DE/ES/FR/IT/PT)
  - Self-gen prompt batch strictly disjoint from the held-out eval set, covering ONLY the 4 selective
    domains: agentic_selfgen (1,400), code_selfgen (1,000), reasoning_selfgen (650), longdoc_selfgen (550).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


CORE_LANGS = {"python", "rust", "c++", "cpp", "c", "typescript", "javascript", "go", "shell", "bash", "sql"}
EOS_ID = 1  # <｜end▁of▁sentence｜>


def doc_hash(s: str) -> str:
    return hashlib.sha1(s[:1024].encode("utf-8", errors="ignore")).hexdigest()[:16]


def strip_code_license_header(txt: str) -> str:
    """Remove synthetic // Language: header and top-of-file license/copyright comment walls."""
    if txt.startswith("// Language:"):
        nl = txt.find("\n")
        if nl != -1:
            txt = txt[nl + 1 :]
    txt = txt.lstrip("\r\n")
    if txt.startswith("/*"):
        end = txt.find("*/")
        if 0 < end < 3000 and any(
            w in txt[:end].lower()
            for w in ("copyright", "license", "spdx", "apache", "mit ", "permission is hereby", "gnu", "redistribution")
        ):
            txt = txt[end + 2 :].lstrip("\r\n")
    lines = txt.splitlines()
    i = 0
    while i < min(len(lines), 50):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith(("//", "#", "--", ";")) and any(
            w in s.lower()
            for w in (
                "copyright", "license", "spdx", "apache", "mit ", "permission", "warranty",
                "author", "all rights reserved", "http://", "https://", "gnu", "bsd",
                "redistribution", "liability", "encoding", "coding:", "-*-",
            )
        ):
            i += 1
            continue
        break
    if i > 0:
        while i < min(len(lines), 55) and lines[i].strip().startswith(("//", "#", "--")):
            low = lines[i].lower()
            if len(lines[i].strip()) <= 3 or any(
                w in low for w in ("license", "copyright", "unless required", "distributed", "software", "without", "terms")
            ):
                i += 1
            else:
                break
        txt = "\n".join(lines[i:]).lstrip("\r\n")
    return txt


def is_core_polyglot_file(raw_doc: str) -> bool:
    if raw_doc.startswith("// Language:"):
        head = raw_doc[:120].lower()
        m = re.search(r"// language:\s*([a-z0-9_+#-]+)", head)
        if m:
            return m.group(1) in CORE_LANGS
    return True


def _sanitize_tools(tools: list | None) -> list | None:
    if not tools:
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "tool").replace("::", "_")
        schema = {"name": name, "description": str(fn.get("description") or "")}
        if isinstance(fn.get("parameters"), dict):
            schema["parameters"] = fn["parameters"]
        out.append({"type": "function", "function": schema})
    return out or None


def render_dsv41_chat(
    tok,
    msgs: list[dict],
    tools: list | None = None,
    add_generation_prompt: bool = False,
    thinking_mode: str = "thinking",
) -> str:
    """Render messages using DeepSeek-V4.1's official chat_template.jinja (DSML tool calls + <think>)."""
    clean_msgs = []
    for m in msgs:
        role = m.get("role", "user")
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        c = m.get("content")
        if c is None:
            c = ""
        elif not isinstance(c, str):
            c = json.dumps(c, ensure_ascii=False)
        # Strip DeepSeek image placeholder if accidentally present in raw text
        c = c.replace("<｜deepseek_image｜>", "[image]")
        item: dict = {"role": role, "content": c}
        if m.get("reasoning_content"):
            item["reasoning_content"] = str(m["reasoning_content"]).replace("<｜deepseek_image｜>", "[image]")
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        args = parsed if isinstance(parsed, dict) else {"raw": args}
                    except Exception:
                        args = {"raw": args}
                elif not isinstance(args, dict):
                    args = {"value": args}
                tname = str(fn.get("name", "tool")).replace("::", "_")
                tcs.append({"type": "function", "function": {"name": tname, "arguments": args}})
            item["tool_calls"] = tcs
        clean_msgs.append(item)

    clean_tools = _sanitize_tools(tools)
    try:
        return tok.apply_chat_template(
            clean_msgs,
            tools=clean_tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            thinking_mode=thinking_mode,
            drop_thinking=False,
        )
    except Exception:
        # Strict DeepSeek-V4.1 fallback matching chat_template.jinja syntax
        parts = ["<｜begin▁of▁sentence｜>"]
        for m in clean_msgs:
            r = m["role"]
            body = m["content"]
            if r == "system":
                parts.append(f"<｜System｜>{body}\n")
            elif r == "user":
                parts.append(f"<｜User｜>{body}")
            elif r == "tool":
                parts.append(f"<｜User｜><tool_result>{body}</tool_result>")
            else:
                seg = "<｜Assistant｜>"
                if m.get("reasoning_content"):
                    seg += f"<think>{m['reasoning_content']}</think>"
                seg += body
                if m.get("tool_calls"):
                    invs = []
                    for tc in m["tool_calls"]:
                        fn = tc["function"]
                        p_lines = []
                        for pk, pv in fn["arguments"].items():
                            is_s = isinstance(pv, str)
                            val = pv if is_s else json.dumps(pv, ensure_ascii=False)
                            p_lines.append(
                                f'<｜DSML｜ parameter name="{pk}" string="{"true" if is_s else "false"}">{val}</｜DSML｜ parameter>'
                            )
                        invs.append(
                            f'<｜DSML｜ invoke name="{fn["name"]}">\n' + "\n".join(p_lines) + "\n</｜DSML｜ invoke>"
                        )
                    seg += "\n\n<｜DSML｜ calls>\n" + "\n".join(invs) + "\n</｜DSML｜ calls>"
                seg += "<｜end▁of▁sentence｜>"
                parts.append(seg)
        if add_generation_prompt:
            parts.append("<｜Assistant｜><think>" if thinking_mode == "thinking" else "<｜Assistant｜></think>")
        return "".join(parts)


def extract_local_git_diffs(max_diffs: int = 900) -> list[str]:
    repos = [
        Path("/home/hawg/htr-xdna-server"),
        Path("/home/hawg/xdna-engine/upstream-htr"),
        Path("/home/hawg/qwen4-npu-work/repos/HTR-vllm"),
        Path("/home/hawg/qwen4-npu-work/repos/HTR-HaloTrellis-Quant-Suite"),
    ]
    diffs: list[str] = []
    seen: set[str] = set()
    for repo in repos:
        if not (repo / ".git").exists():
            continue
        try:
            shas = subprocess.check_output(
                ["git", "-C", str(repo), "log", "-n", "400", "--no-merges", "--format=%H"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=20,
            ).splitlines()
        except Exception:
            continue
        for sha in shas:
            if len(diffs) >= max_diffs:
                break
            try:
                patch = subprocess.check_output(
                    ["git", "-C", str(repo), "show", "--stat", "--patch", "--unified=3", sha],
                    text=True,
                    errors="replace",
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            except Exception:
                continue
            if "diff --git " not in patch or len(patch) < 400 or len(patch) > 28000:
                continue
            if not any(ext in patch[:2000] for ext in (".py", ".c", ".h", ".cu", ".cpp", ".hip", ".rs", ".ts", ".js", ".go", ".sh", ".sql")):
                continue
            h = doc_hash(patch)
            if h not in seen:
                seen.add(h)
                diffs.append(patch)
    return diffs


def split_holdout(items: list, eval_frac: float = 0.12, min_eval: int = 16) -> tuple[list, list]:
    n_eval = max(min_eval, int(len(items) * eval_frac))
    n_eval = min(n_eval, max(1, len(items) // 4))
    return items[:-n_eval], items[-n_eval:]


def pack_eval_domain(tok, docs: list[str], seq_len: int, n_rows: int) -> np.ndarray:
    buf: list[int] = []
    rows: list[list[int]] = []
    for d in docs:
        ids = tok.encode(d, add_special_tokens=False)
        if len(ids) < 32:
            continue
        if ids[-1] != EOS_ID:
            ids.append(EOS_ID)
        buf.extend(ids)
        while len(buf) >= seq_len and len(rows) < n_rows:
            rows.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(rows) >= n_rows:
            break
    if len(rows) < n_rows:
        raise RuntimeError(f"Eval underflow: needed {n_rows}x{seq_len}, got {len(rows)}")
    return np.asarray(rows, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare locked ERNIE-5.5 v4 sources & self-gen prompts for DeepSeek-V4.1")
    ap.add_argument("--tok-dir", default="/home/hawg/work/dsv41-layer0-val", help="Dir with DS-V4.1 tokenizer.json + chat_template.jinja")
    ap.add_argument("--calib-lab", default="/home/hawg/work/calib-v4-lab", help="calib-v4-lab root")
    ap.add_argument("--qwen4-cache", default="/home/hawg/work/qwen4-so4-v4/data", help="Dir with cached wiki/math/hermes JSONs")
    ap.add_argument("--out-dir", default="/home/hawg/work/dsv41-calib-v4", help="Output dir for DS-V4.1 v4 pools & prompts")
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    tok_dir = Path(args.tok_dir)
    lab = Path(args.calib_lab)
    exlr8_src = lab / "exlr8/calibration/sources"
    q4_cache = Path(args.qwen4_cache)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    ct_path = tok_dir / "chat_template.jinja"
    assert ct_path.exists(), f"Missing official DeepSeek-V4.1 chat_template.jinja in {tok_dir}"
    tok.chat_template = ct_path.read_text(encoding="utf-8")
    assert tok.eos_token_id == EOS_ID, f"Expected EOS=1, got {tok.eos_token_id}"
    print(f"[INIT] Loaded DS-V4.1 tokenizer vocab={len(tok)}, eos={tok.eos_token_id} + official chat_template.jinja", flush=True)

    # 1. Pure-SOTA Multi-Turn Agentic (rendered with official DS-V4.1 chat_template.jinja)
    agent_records = []
    with open(lab / "datasets/agentic_sota_combined.jsonl", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("messages") and len(r["messages"]) >= 2:
                agent_records.append(r)
    rng.shuffle(agent_records)
    agent_cal_recs, agent_ev_recs = split_holdout(agent_records, eval_frac=0.10, min_eval=30)
    agent_cal_texts = [render_dsv41_chat(tok, r["messages"], r.get("tools")) for r in agent_cal_recs]
    agent_ev_texts = [render_dsv41_chat(tok, r["messages"], r.get("tools")) for r in agent_ev_recs]
    print(f"[AGENTIC] cal={len(agent_cal_texts)} eval={len(agent_ev_texts)}", flush=True)

    # 2. Raw Polyglot Source Code + real git diff patches (ZERO CodeFeedback/Magicoder!)
    hf_cache = json.loads((lab / "datasets/hf_stream_cache.json").read_text(encoding="utf-8"))
    armf_cache = json.loads((lab / "datasets/arm_f_extra_cache.json").read_text(encoding="utf-8"))
    poly_raw = json.loads((lab / "datasets/polyglot_code_cache.json").read_text(encoding="utf-8"))

    exlr8_code = []
    with open(exlr8_src / "code.jsonl", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r.get("text") or r.get("content") or r.get("code") or ""
            if len(txt) >= 120:
                exlr8_code.append(strip_code_license_header(txt))

    poly_clean = []
    for raw in poly_raw:
        if not is_core_polyglot_file(raw):
            continue
        cleaned = strip_code_license_header(raw)
        if 250 <= len(cleaned) <= 40000:
            poly_clean.append(cleaned)

    code_extra_clean = []
    for raw in hf_cache["code_extra"]:
        cleaned = strip_code_license_header(str(raw))
        if 250 <= len(cleaned) <= 40000:
            code_extra_clean.append(cleaned)

    git_diffs = extract_local_git_diffs(max_diffs=900)
    print(f"[CODE] exlr8={len(exlr8_code)}, poly_core={len(poly_clean)}, code_extra={len(code_extra_clean)}, git_diffs={len(git_diffs)}", flush=True)

    raw_code_all = exlr8_code + poly_clean + code_extra_clean + git_diffs + git_diffs[:400]
    seen_c: set[str] = set()
    code_dedup = []
    rng.shuffle(raw_code_all)
    for c in raw_code_all:
        h = doc_hash(c)
        if h not in seen_c:
            seen_c.add(h)
            code_dedup.append(c)
    code_cal, code_ev = split_holdout(code_dedup, eval_frac=0.10, min_eval=60)
    print(f"[CODE] dedup={len(code_dedup)} -> cal={len(code_cal)} eval={len(code_ev)}", flush=True)

    # 3. Real Diverse Factual Prose (FineWeb-Edu>=4 + 1,500 Wikipedia; 100% REAL, NEVER self-gen!)
    wiki_arts = json.loads((q4_cache / "wikipedia_1500_cache.json").read_text(encoding="utf-8"))
    exlr8_prose = []
    with open(exlr8_src / "prose.jsonl", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r.get("text") or r.get("content") or ""
            if len(txt) >= 200:
                exlr8_prose.append(txt)

    fw_all = [str(x) for x in (hf_cache["fw_edu_extra"] + armf_cache["fw_more"]) if len(str(x)) >= 250]
    rng.shuffle(fw_all)
    rng.shuffle(wiki_arts)
    fw_cal, fw_ev = split_holdout(fw_all, eval_frac=0.08, min_eval=60)
    wiki_cal, wiki_ev = split_holdout(wiki_arts, eval_frac=0.10, min_eval=80)
    factual_cal = exlr8_prose + fw_cal + wiki_cal
    factual_ev = fw_ev + wiki_ev
    rng.shuffle(factual_cal)
    rng.shuffle(factual_ev)
    print(f"[FACTUAL] cal={len(factual_cal)} (fw={len(fw_cal)}, wiki={len(wiki_cal)}, exlr8={len(exlr8_prose)}) eval={len(factual_ev)}", flush=True)

    # 4. Math / Reasoning (rendered with official DS-V4.1 chat_template.jinja)
    math_pairs = json.loads((q4_cache / "openr1_math_raw_cache.json").read_text(encoding="utf-8"))
    exlr8_reason = []
    with open(exlr8_src / "reasoning.jsonl", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("messages"):
                exlr8_reason.append(render_dsv41_chat(tok, r["messages"]))
            elif r.get("text"):
                exlr8_reason.append(r["text"])

    rng.shuffle(math_pairs)
    math_cal_pairs, math_ev_pairs = split_holdout(math_pairs, eval_frac=0.10, min_eval=60)
    math_cal_texts = exlr8_reason + [
        render_dsv41_chat(tok, [{"role": "user", "content": p["problem"]}, {"role": "assistant", "content": p["solution"]}])
        for p in math_cal_pairs
    ]
    math_ev_texts = [
        render_dsv41_chat(tok, [{"role": "user", "content": p["problem"]}, {"role": "assistant", "content": p["solution"]}])
        for p in math_ev_pairs
    ]
    print(f"[MATH] cal={len(math_cal_texts)} eval={len(math_ev_texts)}", flush=True)

    # 5. Structured / Function Calling (rendered with official DS-V4.1 chat_template.jinja)
    fc_recs = json.loads((q4_cache / "hermes_fc_raw_cache.json").read_text(encoding="utf-8"))
    exlr8_struct = []
    with open(exlr8_src / "structured.jsonl", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("messages"):
                exlr8_struct.append(render_dsv41_chat(tok, r["messages"], r.get("tools")))
            elif r.get("text"):
                exlr8_struct.append(r["text"])
    rng.shuffle(fc_recs)
    struct_cal_texts = exlr8_struct + [render_dsv41_chat(tok, m) for m in fc_recs]
    print(f"[STRUCT] cal={len(struct_cal_texts)}", flush=True)

    # 6. Long Multi-Doc 4K/8K
    def make_multidocs(pool: list[str], n_bundles: int, docs_per: int = 4) -> list[str]:
        res = []
        idx = 0
        for _ in range(n_bundles):
            if idx + docs_per > len(pool):
                break
            chunk = pool[idx : idx + docs_per]
            idx += docs_per
            res.append("\n\n".join(f"--- Document {j+1} ---\n{d[:9000]}" for j, d in enumerate(chunk)))
        return res

    long_pool_cal = [d for d in (fw_cal + wiki_cal + code_cal) if len(d) >= 3500]
    long_pool_ev = [d for d in (fw_ev + wiki_ev + code_ev) if len(d) >= 3500]
    rng.shuffle(long_pool_cal)
    rng.shuffle(long_pool_ev)
    longdoc_cal = make_multidocs(long_pool_cal, 750, docs_per=4)
    longdoc_ev = make_multidocs(long_pool_ev, 40, docs_per=4)
    print(f"[LONGDOC] cal={len(longdoc_cal)} eval={len(longdoc_ev)}", flush=True)

    # 7. Multilingual (ZH + JA + KO + DE + ES + FR + IT + PT)
    multi_all = []
    for lang in ("zh", "ja", "ko", "de", "es", "fr", "it", "pt"):
        p = exlr8_src / f"{lang}.jsonl"
        if not p.exists():
            continue
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = r.get("text") or r.get("content") or ""
                if len(txt) >= 120:
                    multi_all.append(txt)
    multi_all += [str(x) for x in (hf_cache["zh_extra"] + armf_cache["zh_more"]) if len(str(x)) >= 120]
    rng.shuffle(multi_all)
    multi_cal, multi_ev = split_holdout(multi_all, eval_frac=0.10, min_eval=60)
    print(f"[MULTILINGUAL] cal={len(multi_cal)} eval={len(multi_ev)}", flush=True)

    # Save off-policy pools
    offpolicy = {
        "agentic_real": agent_cal_texts,
        "code_raw": code_cal,
        "factual_real": factual_cal,
        "math_real": math_cal_texts,
        "structured_real": struct_cal_texts,
        "longdoc_real": longdoc_cal,
        "multilingual_real": multi_cal,
    }
    (out / "offpolicy_pools.json").write_text(json.dumps(offpolicy, ensure_ascii=False), encoding="utf-8")

    # Save strictly disjoint 6-domain held-out eval set (196,608 tokens)
    eval_pack = {
        "agentic_4k": pack_eval_domain(tok, agent_ev_texts, 4096, 8),
        "code_4k": pack_eval_domain(tok, code_ev, 4096, 8),
        "factual_2k": pack_eval_domain(tok, factual_ev, 2048, 16),
        "reasoning_2k": pack_eval_domain(tok, math_ev_texts, 2048, 16),
        "long_doc_8k": pack_eval_domain(tok, longdoc_ev, 8192, 4),
        "multilingual_2k": pack_eval_domain(tok, multi_ev, 2048, 16),
    }
    np.savez(out / "eval_6domain_disjoint.npz", **eval_pack)
    print(f"[EVAL] Saved eval_6domain_disjoint.npz: {sum(int(v.size) for v in eval_pack.values()):,} tokens", flush=True)

    # Build Domain-Selective On-Policy Self-Gen Prompt Batch (~3,600 prompts, 0% factual prose!)
    prompts = []
    pid = 0

    # A. Agentic assistant turns (official DS-V4.1 template ending in <｜Assistant｜><think>)
    for r in agent_cal_recs:
        if pid >= 1400:
            break
        msgs = r["messages"]
        tools = r.get("tools")
        cand_idxs = [i for i in range(1, len(msgs)) if msgs[i].get("role") == "assistant"]
        if not cand_idxs:
            continue
        rng.shuffle(cand_idxs)
        sys_prefix = [msgs[0]] if msgs and msgs[0].get("role") == "system" else []
        taken = 0
        for cut in cand_idxs:
            if pid >= 1400 or taken >= 4:
                break
            prefix_msgs = msgs[:cut]
            prompt_str = render_dsv41_chat(tok, prefix_msgs, tools, add_generation_prompt=True)
            ids = tok.encode(prompt_str, add_special_tokens=False)
            if len(ids) > 3072:
                tail = prefix_msgs[-8:]
                if sys_prefix and (not tail or tail[0] is not sys_prefix[0]):
                    tail = sys_prefix + tail
                prompt_str = render_dsv41_chat(tok, tail, tools, add_generation_prompt=True)
                ids = tok.encode(prompt_str, add_special_tokens=False)
                if len(ids) > 3072:
                    prompt_str = render_dsv41_chat(tok, tail[-4:], None, add_generation_prompt=True)
                    ids = tok.encode(prompt_str, add_special_tokens=False)
            if len(ids) < 64 or len(ids) > 3072:
                continue
            prompts.append({
                "id": f"agent_{pid:04d}",
                "domain": "agentic_selfgen",
                "prompt": prompt_str,
                "max_new_tokens": 768,
                "stop_on_eos": True,
            })
            pid += 1
            taken += 1
    n_agent_p = pid

    # B. Raw polyglot code completion (real file prefix -> raw continuation, NO chat wrapper!)
    n_code_p = 0
    for c in code_cal:
        if n_code_p >= 1000:
            break
        if c.startswith("commit ") or "diff --git " in c[:300]:
            continue
        lines = c.splitlines()
        if len(lines) < 30:
            continue
        split_line = max(12, min(len(lines) // 2, 80))
        prefix = "\n".join(lines[:split_line]) + "\n"
        ids = tok.encode(prefix, add_special_tokens=False)
        if len(ids) < 96 or len(ids) > 1536:
            continue
        prompts.append({
            "id": f"code_{n_code_p:04d}",
            "domain": "code_selfgen",
            "prompt": prefix,
            "max_new_tokens": 640,
            "stop_on_eos": False,
        })
        n_code_p += 1

    # C. Math / Reasoning traces (official DS-V4.1 template ending in <｜Assistant｜><think>)
    n_math_p = 0
    for mp in math_cal_pairs:
        if n_math_p >= 650:
            break
        prompt_str = render_dsv41_chat(
            tok,
            [{"role": "user", "content": mp["problem"] + "\n\nSolve this step by step and give the final answer clearly."}],
            add_generation_prompt=True,
        )
        ids = tok.encode(prompt_str, add_special_tokens=False)
        if len(ids) > 1024:
            continue
        prompts.append({
            "id": f"math_{n_math_p:04d}",
            "domain": "reasoning_selfgen",
            "prompt": prompt_str,
            "max_new_tokens": 1024,
            "stop_on_eos": True,
        })
        n_math_p += 1

    # D. Long Multi-Doc synthesis (official DS-V4.1 template ending in <｜Assistant｜><think>)
    n_ld_p = 0
    for ld in longdoc_cal:
        if n_ld_p >= 550:
            break
        ctx = ld[:11000]
        prompt_str = render_dsv41_chat(
            tok,
            [{
                "role": "user",
                "content": (
                    f"{ctx}\n\n"
                    "Synthesize the key technical facts, relationships, and takeaways across all documents above "
                    "into a clear, structured summary."
                ),
            }],
            add_generation_prompt=True,
        )
        ids = tok.encode(prompt_str, add_special_tokens=False)
        if len(ids) < 800 or len(ids) > 3200:
            continue
        prompts.append({
            "id": f"ld_{n_ld_p:04d}",
            "domain": "longdoc_selfgen",
            "prompt": prompt_str,
            "max_new_tokens": 640,
            "stop_on_eos": True,
        })
        n_ld_p += 1

    prompt_path = out / "selfgen_prompts.jsonl"
    with open(prompt_path, "w", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(
        f"[SELFGEN-PROMPTS] Wrote {len(prompts)} DS-V4.1 prompts -> {prompt_path} "
        f"(agent={n_agent_p}, code={n_code_p}, math={n_math_p}, longdoc={n_ld_p}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
