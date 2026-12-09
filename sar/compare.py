"""两份轨迹（同一批题）的配对比较；也负责把轨迹转成语义评判的输入。

    python -m sar.compare items   --traj runs/r1/dev_selected.jsonl --out runs/r1/judge/items_selected.jsonl
    python -m sar.compare compare --base runs/r0/dev_greedy.jsonl --new runs/r1/dev_selected.jsonl \
        [--base-judged … --new-judged …] --out runs/r1/compare.json

判定（docs/R1_运行说明.md 规则 S）：EM 的配对差 > 0，配对 bootstrap 95% 区间下界 > 0，且单侧符号检验 p < 0.05。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb

from common.jsonio import read_jsonl, write_json, write_jsonl
from common.stats import paired_bootstrap


def sign_test(wins: int, losses: int) -> float:
    """单侧符号检验：P(X ≥ wins)，X ~ Binomial(wins + losses, 0.5)；平局不计。"""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def align(base: list[dict], new: list[dict]) -> tuple[list[dict], list[dict]]:
    b = {r["qid"]: r for r in base}
    n = {r["qid"]: r for r in new}
    if set(b) != set(n):
        raise SystemExit(f"两份轨迹的题目不一致：只在 base {len(set(b) - set(n))}，只在 new {len(set(n) - set(b))}")
    keys = sorted(b)
    return [b[k] for k in keys], [n[k] for k in keys]


def paired(name: str, a: list[float], b: list[float]) -> dict:
    r = paired_bootstrap(a, b, seed=20262703)
    r["sign_p"] = sign_test(r["wins"], r["losses"])
    r["sign_p_neg"] = sign_test(r["losses"], r["wins"])
    r["metric"] = name
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def describe(recs: list[dict]) -> dict:
    n = len(recs)
    st = Counter(r["status"] for r in recs)
    return {
        "answered_rate": round(st["answered"] / n, 4),
        "status": dict(st),
        "mean_search": round(sum(r["n_search"] for r in recs) / n, 3),
        "search_hist": dict(sorted(Counter(r["n_search"] for r in recs).items())),
        "mean_model_tokens": round(sum(r["n_model_tokens"] for r in recs) / n, 1),
    }


def by_source(recs_a: list[dict], recs_b: list[dict], key: str) -> dict:
    out = {}
    for src in sorted({r["qid"].split(":")[0] for r in recs_a}):
        ia = [i for i, r in enumerate(recs_a) if r["qid"].startswith(src + ":")]
        out[src] = paired(key, [float(recs_a[i][key]) for i in ia], [float(recs_b[i][key]) for i in ia])
    return out


def cmd_items(a) -> None:
    recs = list(read_jsonl(a.traj))
    rows = [
        {"id": r["qid"], "question": r["question"], "answer": r["golds"], "prediction": r.get("answer") or ""}
        for r in recs
    ]
    write_jsonl(a.out, rows)
    print(f"{len(rows)} 条 → {a.out}")


def attach_semantic(recs: list[dict], judged: str) -> None:
    v = {r["id"]: r["semantic"] for r in read_jsonl(judged)}
    for r in recs:
        if r["qid"] not in v:
            raise SystemExit(f"{judged} 缺 {r['qid']}")
        r["semantic"] = v[r["qid"]]


def cmd_compare(a) -> None:
    base, new = align(list(read_jsonl(a.base)), list(read_jsonl(a.new)))
    em = paired("em", [float(r["em"]) for r in base], [float(r["em"]) for r in new])
    res: dict = {
        "base": a.base,
        "new": a.new,
        "n": len(base),
        "em": em,
        "em_by_source": by_source(base, new, "em"),
        "f1": paired("f1", [float(r["f1"]) for r in base], [float(r["f1"]) for r in new]),
        "describe": {"base": describe(base), "new": describe(new)},
        "rule_S": {
            "diff_gt_0": em["diff"] > 0,
            "ci_low_gt_0": em["ci_low"] > 0,
            "sign_p_lt_0.05": em["sign_p"] < 0.05,
        },
    }
    res["rule_S"]["pass"] = all(res["rule_S"].values())
    if a.base_judged and a.new_judged:
        attach_semantic(base, a.base_judged)
        attach_semantic(new, a.new_judged)
        res["semantic"] = paired("semantic", [float(r["semantic"]) for r in base], [float(r["semantic"]) for r in new])
        res["semantic_by_source"] = by_source(base, new, "semantic")
    if a.primary not in res:
        raise SystemExit(f"主指标 {a.primary} 需要 --base-judged 与 --new-judged")
    res["primary"] = a.primary
    res["verdict"] = verdict(res[a.primary])
    write_json(a.out, res)
    print(
        json.dumps({k: res[k] for k in ("n", "primary", a.primary, "verdict", "rule_S")}, ensure_ascii=False, indent=1)
    )


def verdict(r: dict) -> str:
    """双向判定（R2 规则 Q）：new 更好 / base 更好 / 没有显著差别。三个条件同时满足才算显著。"""
    if r["diff"] > 0 and r["ci_low"] > 0 and r["sign_p"] < 0.05:
        return "new_better"
    if r["diff"] < 0 and r["ci_high"] < 0 and r["sign_p_neg"] < 0.05:
        return "base_better"
    return "no_significant_difference"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.compare")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("items")
    s.add_argument("--traj", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_items)
    s = sub.add_parser("compare")
    s.add_argument("--base", required=True)
    s.add_argument("--new", required=True)
    s.add_argument("--base-judged", default=None)
    s.add_argument("--new-judged", default=None)
    s.add_argument("--primary", choices=("em", "semantic"), default="em")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
