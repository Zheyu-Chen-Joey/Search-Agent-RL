"""在一个题目文件上跑多轮检索 Agent，写出逐条轨迹与汇总。

    python -m sar.evaluate run --data data/splits/dev.jsonl --model Qwen/Qwen3-8B --revision ... --load-4bit \
        --out runs/r0/dev_8b_greedy.jsonl                     # 贪心，基线
    python -m sar.evaluate run ... --n 5 --temperature 1.0 --limit 100 --out runs/r0/dev_8b_s5.jsonl
    python -m sar.evaluate summarize --traj runs/r0/dev_8b_greedy.jsonl
    python -m sar.evaluate recall --data data/splits/dev.jsonl --out runs/r0/bm25_recall.json   # 只作描述

按题分批（--chunk）写盘，中断后加 --resume 接着跑。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from common.jsonio import read_jsonl, write_json

from . import rollout
from .metrics import exact_match, f1, is_abstain, normalize_answer
from .prompt import PROMPT_TAG, user_message
from .retriever import HTTPRetriever


def score(rec: dict) -> dict:
    a = rec.get("answer")
    return {"em": exact_match(a, rec["golds"]), "f1": round(f1(a, rec["golds"]), 4), "abstain": is_abstain(a)}


def summarize(recs: list[dict]) -> dict:
    n = len(recs)
    st = Counter(r["status"] for r in recs)
    by_src: dict[str, list[float]] = {}
    for r in recs:
        by_src.setdefault(r["qid"].split(":")[0], []).append(float(r["em"]))
    groups: dict[str, list[float]] = {}
    for r in recs:
        groups.setdefault(r["qid"], []).append(float(r["em"]))
    mixed = sum(1 for g in groups.values() if len(g) > 1 and 0 < sum(g) < len(g))
    return {
        "n": n,
        "em": round(sum(r["em"] for r in recs) / n, 4),
        "f1": round(sum(r["f1"] for r in recs) / n, 4),
        "status": dict(st),
        "answered_rate": round(st["answered"] / n, 4),
        "abstain_rate": round(sum(r["abstain"] for r in recs) / n, 4),
        "mean_search": round(sum(r["n_search"] for r in recs) / n, 3),
        "search_hist": dict(sorted(Counter(r["n_search"] for r in recs).items())),
        "mean_model_tokens": round(sum(r["n_model_tokens"] for r in recs) / n, 1),
        "em_by_source": {k: round(sum(v) / len(v), 4) for k, v in by_src.items()},
        "groups": len(groups),
        "mixed_groups": mixed,
    }


def cmd_run(a) -> None:
    from .hf_policy import HFPolicy

    rows = list(read_jsonl(a.data))[: a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        if not a.resume:
            raise SystemExit(f"{out} 已存在：接着跑加 --resume")
        done = {r["qid"] for r in read_jsonl(out)}
    todo = [r for r in rows if r["id"] not in done]
    if a.mem_cap_gb:
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(a.mem_cap_gb, total - 0.5) / total)
    pol = HFPolicy(a.model, a.revision, a.load_4bit, adapter=a.adapter, gen_batch=a.gen_batch, seed=a.seed)
    ret = HTTPRetriever(a.retriever, cache=a.cache)
    meta = {
        "policy": pol.name,
        "adapter": a.adapter,
        "n": a.n,
        "sample": a.n > 1 or a.sample,
        "temperature": a.temperature,
        "prompt": PROMPT_TAG,
        "retriever": ret.tag,
    }
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo[i : i + a.chunk]
            trajs = rollout.run(pol, ret, batch, user_message, n=a.n, sample=meta["sample"], temperature=a.temperature)
            for t in trajs:
                rec = t.record(pol.decode)
                rec.update(score(rec), **meta)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"{len(done) + i + len(batch)}/{len(rows)}  {el / (i + len(batch)):.1f} 秒/题", flush=True)
    s = summarize(list(read_jsonl(out)))
    s.update(meta, seconds_per_question=round((time.time() - t0) / max(1, len(todo)), 2))
    write_json(out.with_suffix(".summary.json"), s)
    print(json.dumps(s, ensure_ascii=False))


def cmd_summarize(a) -> None:
    s = summarize(list(read_jsonl(a.traj)))
    write_json(Path(a.traj).with_suffix(".summary.json"), s)
    print(json.dumps(s, ensure_ascii=False, indent=1))


def cmd_recall(a) -> None:
    """只作描述：用原问题检索前 k 篇，正文里出现任一标准答案（归一化后）的比例。"""
    rows = list(read_jsonl(a.data))
    ret = HTTPRetriever(a.retriever, cache=a.cache)
    hits = ret.search_batch([r["question"] for r in rows], a.k)
    found: dict[str, list[int]] = {}
    for r, h in zip(rows, hits, strict=True):
        text = normalize_answer(" ".join(x["title"] + " " + x["text"] for x in h))
        ok = any(f" {normalize_answer(g)} " in f" {text} " for g in r["golden_answers"])
        found.setdefault(r["source"], []).append(int(ok))
    res = {"retriever": ret.tag, "k": a.k, **{k: round(sum(v) / len(v), 4) for k, v in found.items()}}
    write_json(a.out, res)
    print(res)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.evaluate")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--data", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--revision", default=None)
    s.add_argument("--load-4bit", action="store_true")
    s.add_argument("--adapter", default=None)
    s.add_argument("--n", type=int, default=1)
    s.add_argument("--sample", action="store_true")
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--gen-batch", type=int, default=8)
    s.add_argument("--chunk", type=int, default=16)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--retriever", default="http://127.0.0.1:8765")
    s.add_argument("--cache", default="runs/retrieval_cache.sqlite")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--mem-cap-gb", type=float, default=15.0, help="显存上限；超出时生成自动拆批，0 = 不限")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("summarize")
    s.add_argument("--traj", required=True)
    s.set_defaults(fn=cmd_summarize)
    s = sub.add_parser("recall")
    s.add_argument("--data", required=True)
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--retriever", default="http://127.0.0.1:8765")
    s.add_argument("--cache", default="runs/retrieval_cache.sqlite")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_recall)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
