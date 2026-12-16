#!/usr/bin/env python3
"""Generate domain-selective on-policy DeepSeek-V4.1-Flash-1214 self-gen completions
from `selfgen_prompts.jsonl` -> `selfgen_completions.jsonl.gz` (locked ERNIE-5.5 v4 recipe).

Strict quality guards:
  - Uses DeepSeek-V4.1's exact EOS IDs ({1: <｜end▁of▁sentence｜>, 128805: <|EOT|>})
  - Applies real-time EOS + 8-gram loop early trimming (`find_clean_prefix_len`) on generated
    token IDs so ZERO degenerate repetition tails ever enter MaCa Hessians.
  - Resumable JSONL checkpointing (skips prompt IDs already completed on restart).

Backends:
  - --backend openai : Fast concurrent client against a local vLLM / SGLang TP=8 server (~15-25 min)
  - --backend native : Direct torch.distributed TP=8 generation via DeepSeek's official inference/model.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer


DSV41_EOS_IDS = {1, 128805}  # <｜end▁of▁sentence｜>, <|EOT|>


def find_clean_prefix_len(gen_seq: list[int], eos_ids: set[int] = DSV41_EOS_IDS) -> int:
    """Return index up to first EOS (inclusive) or first repeated 8-gram loop onset (exclusive)."""
    seen8: dict[tuple[int, ...], int] = {}
    for i, t in enumerate(gen_seq):
        if t in eos_ids:
            return i + 1
        if i >= 7:
            g8 = tuple(gen_seq[i - 7 : i + 1])
            cnt = seen8.get(g8, 0) + 1
            seen8[g8] = cnt
            if cnt >= 2:
                return max(0, i - 7)
    return len(gen_seq)


def trim_and_format_completion(tok: Tokenizer, prompt_str: str, gen_ids: list[int],
                               stop_on_eos: bool, eos_ids: set[int] = DSV41_EOS_IDS) -> tuple[str, int, bool]:
    """Apply EOS + 8-gram guard to generated token IDs and return (full_text, clean_gen_tokens, looped)."""
    raw_len = len(gen_ids)
    clean_len = find_clean_prefix_len(gen_ids, eos_ids if stop_on_eos else set())
    hit_eos = stop_on_eos and clean_len > 0 and gen_ids[clean_len - 1] in eos_ids
    looped = (clean_len < raw_len) and not hit_eos
    clean_ids = gen_ids[:clean_len]
    # Keep EOS/special tokens intact when decoding back to text for downstream packing
    comp_text = tok.decode(clean_ids, skip_special_tokens=False)
    return prompt_str + comp_text, clean_len, looped


def _post_completions(base_url: str, model: str, prompt_ids: list[int], max_tokens: int,
                      temperature: float, top_p: float, rep_penalty: float, stop_on_eos: bool):
    payload: dict = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": rep_penalty,
        "echo": False,
        "skip_special_tokens": False,
    }
    if stop_on_eos:
        payload["stop_token_ids"] = sorted(DSV41_EOS_IDS)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    if "token_ids" in choice and choice["token_ids"] is not None:
        return [int(x) for x in choice["token_ids"]]
    return choice.get("text", "")


def run_openai(args, prompts: list[dict], done_ids: set[str], tok: Tokenizer, ckpt_jsonl: Path):
    todo = [p for p in prompts if p["id"] not in done_ids]
    print(f"[SELFGEN-OPENAI] {len(todo)}/{len(prompts)} prompts remaining, concurrency={args.concurrency}", flush=True)
    t0 = time.perf_counter()
    tot_gen, tot_loop = 0, 0

    def _work(p: dict):
        pids = tok.encode(p["prompt"], add_special_tokens=False).ids
        res = _post_completions(
            args.base_url, args.model_name, pids, int(p["max_new_tokens"]),
            args.temperature, args.top_p, args.rep_penalty, bool(p.get("stop_on_eos", True)),
        )
        gids = tok.encode(res, add_special_tokens=False).ids if isinstance(res, str) else res
        full_txt, clen, looped = trim_and_format_completion(tok, p["prompt"], gids, bool(p.get("stop_on_eos", True)))
        return {
            "id": p["id"],
            "domain": p["domain"],
            "clean_gen_tokens": clen,
            "looped": looped,
            "text": full_txt,
        }

    with open(ckpt_jsonl, "a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_work, p) for p in todo]
            completed = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tot_gen += rec["clean_gen_tokens"]
                tot_loop += int(rec["looped"])
                completed += 1
                if completed % 50 == 0 or completed == len(todo):
                    fh.flush()
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{completed}/{len(todo)}] clean_gen={tot_gen:,} tok ({tot_gen/max(dt,1e-6):.0f} tok/s), "
                        f"loop_trimmed={tot_loop}",
                        flush=True,
                    )


def run_native(args, prompts: list[dict], done_ids: set[str], tok: Tokenizer, ckpt_jsonl: Path):
    """Direct torch.distributed TP=8 generation via DeepSeek-V4.1 official inference/model.py."""
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    if args.inference_dir not in sys.path:
        sys.path.insert(0, args.inference_dir)
    import model as ds_model
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(dev)

    with open(args.config_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    margs = ds_model.ModelArgs(**{k: v for k, v in cfg.items() if hasattr(ds_model.ModelArgs, k)})
    margs.max_batch_size = 1
    margs.max_seq_len = 8192
    hf_tok = AutoTokenizer.from_pretrained(args.mp_ckpt_dir, trust_remote_code=True)
    net = ds_model.Transformer(margs, tokenizer=hf_tok)
    load_model(net, os.path.join(args.mp_ckpt_dir, f"model{rank}-mp{world_size}.safetensors"))
    net.eval()

    def sample_next(logits, recent_ids):
        logits = logits.float()
        if args.rep_penalty != 1.0 and recent_ids.shape[1] > 0:
            win = recent_ids[:, -512:]
            sc = torch.gather(logits, 1, win)
            sc = torch.where(sc < 0, sc * args.rep_penalty, sc / args.rep_penalty)
            logits.scatter_(1, win, sc)
        logits = logits / args.temperature
        sl, si = torch.sort(logits, descending=True, dim=-1)
        p = F.softmax(sl, dim=-1)
        sl.masked_fill_((p.cumsum(dim=-1) - p) > args.top_p, float("-inf"))
        pick = torch.multinomial(F.softmax(sl, dim=-1), num_samples=1)
        return torch.gather(si, 1, pick)

    todo = [p for p in prompts if p["id"] not in done_ids]
    fh = open(ckpt_jsonl, "a", encoding="utf-8") if rank == 0 else None
    try:
        for idx, p in enumerate(todo):
            pids = tok.encode(p["prompt"], add_special_tokens=False).ids
            max_new = int(p["max_new_tokens"])
            stop_eos = bool(p.get("stop_on_eos", True))
            prompt_t = torch.tensor([pids], dtype=torch.long, device=dev)
            gen_ids: list[int] = []
            hist = prompt_t
            _, logits, _ = net(prompt_t, start_pos=0)
            for step in range(max_new):
                nxt = sample_next(logits, hist)
                if world_size > 1:
                    dist.broadcast(nxt, src=0)
                tid = int(nxt.item())
                gen_ids.append(tid)
                if stop_eos and tid in DSV41_EOS_IDS:
                    break
                hist = torch.cat([hist, nxt], dim=1)
                _, logits, _ = net(nxt, start_pos=len(pids) + step)
            if rank == 0:
                full_txt, clen, looped = trim_and_format_completion(tok, p["prompt"], gen_ids, stop_eos)
                fh.write(json.dumps({
                    "id": p["id"], "domain": p["domain"],
                    "clean_gen_tokens": clen, "looped": looped, "text": full_txt,
                }, ensure_ascii=False) + "\n")
                if (idx + 1) % 20 == 0 or idx + 1 == len(todo):
                    fh.flush()
                    print(f"  [native {idx+1}/{len(todo)}] last clean_gen={clen}", flush=True)
    finally:
        if fh is not None:
            fh.close()
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1 domain-selective on-policy self-gen runner (locked v4)")
    ap.add_argument("--prompts", required=True, help="Path to selfgen_prompts.jsonl")
    ap.add_argument("--out", required=True, help="Output selfgen_completions.jsonl.gz")
    ap.add_argument("--tokenizer", required=True, help="Path to DeepSeek-V4.1 tokenizer.json (or dir)")
    ap.add_argument("--backend", choices=["openai", "native"], default="openai")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-name", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--mp-ckpt-dir", default="")
    ap.add_argument("--inference-dir", default="")
    ap.add_argument("--config-json", default="")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep-penalty", type=float, default=1.08)
    args = ap.parse_args()

    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))

    prompts = [json.loads(ln) for ln in Path(args.prompts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_gz = Path(args.out)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    ckpt_jsonl = out_gz.with_suffix(".partial.jsonl")

    done_ids: set[str] = set()
    if ckpt_jsonl.exists():
        for ln in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass

    if args.backend == "openai":
        run_openai(args, prompts, done_ids, tok, ckpt_jsonl)
    else:
        run_native(args, prompts, done_ids, tok, ckpt_jsonl)

    if int(os.environ.get("RANK", "0")) == 0:
        by_dom: dict[str, int] = {}
        n_rows = 0
        with open(ckpt_jsonl, "r", encoding="utf-8") as fin, gzip.open(out_gz, "wt", encoding="utf-8") as fout:
            for ln in fin:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("clean_gen_tokens", 0) >= 32:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + int(r["clean_gen_tokens"])
                    n_rows += 1
        print(f"DONE! Packed {n_rows} clean on-policy completions -> {out_gz} (tokens by domain: {by_dom})", flush=True)


if __name__ == "__main__":
    main()
