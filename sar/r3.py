"""R3：7 个公开测试集上的最终评测（每个模型只评一次）。

    python -m sar.r3 build  --splits data/splits --out runs/r3/test_all.jsonl     # 核对哈希后合并
    python -m sar.r3 report --test runs/r3/test_all.jsonl \
        --sys r0=runs/r3/r0.jsonl:runs/r3/judge/j14_r0.jsonl r1=… r2=… --out runs/r3/report.json

规则见 docs/R3_运行说明.md（T1–T4）；测试集在 R0 划分时封存，R3 之前没有任何脚本读取过。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.jsonio import read_jsonl, sha256_ids, write_json, write_jsonl

from .compare import align, attach_semantic, describe, paired, verdict
from .data import TEST_SETS

ORDER = ["nq", "triviaqa", "popqa", "hotpotqa", "2wiki", "musique", "bamboogle"]
IN_DOMAIN = {"nq_test", "hotpotqa_dev"}  # 训练用的是 NQ train 与 HotpotQA train
SRC = {name: TEST_SETS[name] for name in ORDER}  # 名字 → id 前缀（来源）


def cmd_build(a) -> None:
    splits = Path(a.splits)
    card = json.loads((splits / "split_card.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for name in ORDER:
        part = list(read_jsonl(splits / f"test_{name}.jsonl"))
        want = card["sets"][f"test_{name}"]["ids_sha256"]
        got = sha256_ids(r["id"] for r in part)
        if got != want:
            raise SystemExit(f"test_{name} 的 id 哈希和划分时记录的不一致：{got} ≠ {want}")
        rows += part
    write_jsonl(a.out, rows)
    print(f"7 个测试集哈希核对通过，共 {len(rows)} 题 → {a.out}")


def by_set(recs: list[dict], key: str) -> dict[str, float]:
    out = {}
    for name in ORDER:
        xs = [float(r[key]) for r in recs if r["qid"].startswith(SRC[name] + ":")]
        out[name] = round(sum(xs) / len(xs), 4) if xs else None
    vals = [v for v in out.values() if v is not None]
    out["macro_avg"] = round(sum(vals) / len(vals), 4)
    return out


def subset(recs: list[dict], which: str) -> list[dict]:
    if which == "all":
        return recs
    ind = which == "in_domain"
    return [r for r in recs if (r["qid"].split(":")[0] in IN_DOMAIN) == ind]


def pair(base: list[dict], new: list[dict], key: str, which: str) -> dict:
    b, n = subset(base, which), subset(new, which)
    r = paired(key, [float(x[key]) for x in b], [float(x[key]) for x in n])
    r["verdict"] = verdict(r)
    return r


def per_set_pairs(base: list[dict], new: list[dict], key: str) -> dict:
    out = {}
    for name in ORDER:
        ib = [x for x in base if x["qid"].startswith(SRC[name] + ":")]
        ix = [x for x in new if x["qid"].startswith(SRC[name] + ":")]
        out[name] = paired(key, [float(x[key]) for x in ib], [float(x[key]) for x in ix])
    return out


def report(systems: dict[str, list[dict]]) -> dict:
    names = list(systems)
    ref = systems[names[0]]
    for k in names[1:]:  # 同一批题、同一顺序
        _, systems[k] = align(ref, systems[k])
    ref = sorted(ref, key=lambda r: r["qid"])
    systems[names[0]] = ref
    res: dict = {"n": len(ref), "tables": {}, "describe": {}, "rules": {}, "pairs": {}}
    for k, recs in systems.items():
        res["tables"][k] = {"em": by_set(recs, "em"), "f1": by_set(recs, "f1")}
        if all("semantic" in r for r in recs):
            res["tables"][k]["semantic"] = by_set(recs, "semantic")
        res["describe"][k] = {
            name: describe([r for r in recs if r["qid"].startswith(SRC[name] + ":")]) for name in ORDER
        }
    r0, r1, r2 = systems["r0"], systems["r1"], systems["r2"]
    res["rules"] = {
        "T1_r1_vs_r0_em_all": pair(r0, r1, "em", "all"),
        "T2_r2_vs_r0_em_all": pair(r0, r2, "em", "all"),
        "T3_r2_vs_r1_semantic_all": pair(r1, r2, "semantic", "all"),
        "T4_r1_vs_r0_em_ood": pair(r0, r1, "em", "out_of_domain"),
    }
    for (a, b), (x, y) in {("r0", "r1"): (r0, r1), ("r0", "r2"): (r0, r2), ("r1", "r2"): (r1, r2)}.items():
        key = f"{b}_vs_{a}"
        res["pairs"][key] = {
            m: {
                "all": pair(x, y, m, "all"),
                "in_domain": pair(x, y, m, "in_domain"),
                "out_of_domain": pair(x, y, m, "out_of_domain"),
                "per_set": per_set_pairs(x, y, m),
            }
            for m in ("em", "semantic")
        }
    return res


def cmd_report(a) -> None:
    systems = {}
    for spec in a.sys:
        name, _, paths = spec.partition("=")
        traj, _, judged = paths.partition(":")
        recs = list(read_jsonl(traj))
        if judged:
            attach_semantic(recs, judged)
        systems[name] = recs
    n_test = sum(1 for _ in read_jsonl(a.test))
    if any(len(v) != n_test for v in systems.values()):
        raise SystemExit("有系统没有评完全部测试题")
    res = report(systems)
    write_json(a.out, res)
    rows = [f"| 系统 | {' | '.join(ORDER)} | 平均 |", "|" + " --- |" * (len(ORDER) + 2)]
    for k, t in res["tables"].items():
        rows.append(f"| {k} | " + " | ".join(f"{t['em'][n]:.3f}" for n in ORDER) + f" | {t['em']['macro_avg']:.3f} |")
    print("EM\n" + "\n".join(rows))
    print(
        json.dumps(
            {k: {x: v[x] for x in ("diff", "ci_low", "ci_high", "verdict")} for k, v in res["rules"].items()},
            ensure_ascii=False,
            indent=1,
        )
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.r3")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build")
    s.add_argument("--splits", default="data/splits")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("report")
    s.add_argument("--test", required=True)
    s.add_argument("--sys", nargs="+", required=True, help="名字=轨迹.jsonl:14B评判.jsonl（名字须含 r0 r1 r2）")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
