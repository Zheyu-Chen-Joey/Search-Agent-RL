"""R0：语义评判在 NQ 上的补验（W24 只在 HotpotQA 上验证过）。

    python -m sar.labels sample --traj runs/r0/dev_greedy.jsonl --out-dir runs/r0/labels
    # 人工只填 label_sheet.csv 的 label（1 / 0）与 note；看不到 EM、抽样层和评判结果
    python -m sar.labels check --dir runs/r0/labels
    python -m sar.judge score --items runs/r0/labels/items.jsonl <8B 底座> --out runs/r0/labels/judge8.jsonl
    python -m sar.judge score --items runs/r0/labels/items.jsonl <14B> --out runs/r0/labels/judge14.jsonl
    python -m sar.labels report --dir runs/r0/labels \
        --judged 8b=…/judge8.jsonl 14b=…/judge14.jsonl --out runs/r0/judge_nq.json

规则：两个评判分别判定，一致率 ≥ 0.90 且人工判 0 中评判判 1 ≤ 0.10；只算一次，不在这 100 道上改提示词。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from common.jsonio import read_jsonl, write_json, write_jsonl

from .judge import agreement
from .metrics import exact_match, is_abstain

LABEL_SEED = 20262602
N_EM_WRONG = 50
N_RANDOM = 50
MIN_AGREEMENT = 0.90
MAX_FALSE_ACCEPT = 0.10


def cmd_sample(a) -> None:
    """从基线的开发集轨迹里抽 NQ 题：作答了、不是放弃、EM 判错的 N_EM_WRONG 道 + 其余 NQ 题随机 N_RANDOM 道。"""
    out = Path(a.out_dir)
    if (out / "sample_key.jsonl").exists() and not a.overwrite:
        sys.exit(f"{out / 'sample_key.jsonl'} 已存在：只抽一次。")
    recs = [r for r in read_jsonl(a.traj) if r["qid"].startswith(a.source + ":")]
    recs.sort(key=lambda r: r["qid"])
    rng = random.Random(a.seed)
    pred = lambda r: r.get("answer") or ""  # noqa: E731
    em_wrong = [r for r in recs if pred(r).strip() and not is_abstain(pred(r)) and not exact_match(pred(r), r["golds"])]
    pick_wrong = rng.sample(em_wrong, min(N_EM_WRONG, len(em_wrong)))
    chosen_ids = {r["qid"] for r in pick_wrong}
    rest = [r for r in recs if r["qid"] not in chosen_ids]
    pick_rand = rng.sample(rest, min(N_RANDOM, len(rest)))
    chosen = [(r, "em_wrong") for r in pick_wrong] + [(r, "random") for r in pick_rand]
    rng.shuffle(chosen)
    out.mkdir(parents=True, exist_ok=True)
    keys, items = [], []
    with open(out / "label_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "question", "gold", "prediction", "label", "note"])
        for no, (r, stratum) in enumerate(chosen, 1):
            p = pred(r) or "(no answer)"
            w.writerow([no, r["question"], " | ".join(r["golds"]), p, "", ""])
            keys.append({"no": no, "id": r["qid"], "stratum": stratum, "em": exact_match(pred(r), r["golds"])})
            items.append({"id": r["qid"], "question": r["question"], "answer": r["golds"], "prediction": pred(r)})
    write_jsonl(out / "sample_key.jsonl", keys)
    write_jsonl(out / "items.jsonl", items)
    write_json(
        out / "sample_card.json",
        {
            "seed": a.seed,
            "traj": str(a.traj),
            "source": a.source,
            "n_pool": len(recs),
            "n_em_wrong_pool": len(em_wrong),
            "n": len(chosen),
        },
    )
    print(
        f"{a.source}：{len(recs)} 题，EM 判错且作答 {len(em_wrong)}；抽 {len(pick_wrong)} + {len(pick_rand)} 道 → {out}"
    )


def read_labels(path: Path) -> dict[int, int]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r["no"] for r in rows if r["label"].strip() not in ("0", "1")]
    if bad:
        sys.exit(f"还有 {len(bad)} 道没有标注或不是 0 / 1：{bad[:10]}…")
    return {int(r["no"]): int(r["label"]) for r in rows}


def evaluate(keys: list[dict], labels: dict[int, int], verdicts: dict[str, dict]) -> dict:
    human = [labels[k["no"]] for k in keys]
    system = [verdicts[k["id"]]["semantic"] for k in keys]
    res = agreement(human, system)
    res["pass_agreement"] = res["agreement"] >= MIN_AGREEMENT
    res["pass_false_accept"] = res["false_accept_rate"] is not None and res["false_accept_rate"] <= MAX_FALSE_ACCEPT
    res["pass"] = res["pass_agreement"] and res["pass_false_accept"]
    sub = [(h, s) for k, h, s in zip(keys, human, system, strict=False) if verdicts[k["id"]]["how"] == "judge"]
    res["judge_only"] = agreement([h for h, _ in sub], [s for _, s in sub])  # 只作描述
    for stratum in ("em_wrong", "random"):
        hs = [(h, s) for k, h, s in zip(keys, human, system, strict=False) if k["stratum"] == stratum]
        res[f"stratum_{stratum}"] = agreement([h for h, _ in hs], [s for _, s in hs])
    return res


def cmd_report(a) -> None:
    d = Path(a.dir)
    keys = list(read_jsonl(d / "sample_key.jsonl"))
    labels = read_labels(d / "label_sheet.csv")
    out = {"rules": {"min_agreement": MIN_AGREEMENT, "max_false_accept": MAX_FALSE_ACCEPT}, "judges": {}}
    items = {r["id"]: r for r in read_jsonl(d / "items.jsonl")}
    for spec in a.judged:
        name, _, path = spec.partition("=")
        v = {r["id"]: r for r in read_jsonl(path)}
        res = evaluate(keys, labels, v)
        res["judge"] = next(iter(v.values()))["judge"]
        res["disagreements"] = [
            {"no": k["no"], **items[k["id"]], "human": labels[k["no"]], **v[k["id"]]}
            for k in keys
            if labels[k["no"]] != v[k["id"]]["semantic"]
        ]
        out["judges"][name] = res
        print(name, json.dumps({x: res[x] for x in ("agreement", "false_accept_rate", "pass")}, ensure_ascii=False))
    out["human_correct"] = sum(labels.values())
    write_json(a.out, out)


def cmd_check(a) -> None:
    labels = read_labels(Path(a.dir) / "label_sheet.csv")
    print(f"{len(labels)} 道都已标注（判对 {sum(labels.values())}）")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.labels")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--traj", required=True, help="sar.evaluate run 的输出（基线、贪心）")
    s.add_argument("--source", default="nq_train")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--seed", type=int, default=LABEL_SEED)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_sample)
    s = sub.add_parser("check", help="确认标注表已全部填好")
    s.add_argument("--dir", required=True)
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("report")
    s.add_argument("--dir", required=True)
    s.add_argument("--judged", nargs="+", required=True, help="名字=judge score 的输出，例如 14b=x.jsonl")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
