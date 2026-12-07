"""数据：从 FlashRAG_datasets（Search-R1 用的同一份预处理）下载并一次性划分。

    python -m sar.data download --out data/raw
    python -m sar.data split --raw data/raw --out data/splits

划分（种子 20262601，只做一次，见 docs/R0_运行说明.md）：
  train_pool  NQ train + HotpotQA train，去掉开发集
  dev         NQ train 留出 250 + HotpotQA train 留出 250（R0–R2 的判定与选 checkpoint）
  test_<名>   7 个公开集各固定抽 500（Bamboogle 全部 125）；只在 R3 读取
每条：id、question、golden_answers、source。
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from common.jsonio import read_jsonl, sha256_file, sha256_ids, write_json, write_jsonl

REPO = "RUC-NLPIR/FlashRAG_datasets"
FILES = {
    "nq_train": "nq/train.jsonl",
    "hotpotqa_train": "hotpotqa/train.jsonl",
    "nq_test": "nq/test.jsonl",
    "triviaqa_test": "triviaqa/test.jsonl",
    "popqa_test": "popqa/test.jsonl",
    "hotpotqa_dev": "hotpotqa/dev.jsonl",
    "2wiki_dev": "2wikimultihopqa/dev.jsonl",
    "musique_dev": "musique/dev.jsonl",
    "bamboogle_test": "bamboogle/test.jsonl",
}
TEST_SETS = {
    "nq": "nq_test",
    "triviaqa": "triviaqa_test",
    "popqa": "popqa_test",
    "hotpotqa": "hotpotqa_dev",
    "2wiki": "2wiki_dev",
    "musique": "musique_dev",
    "bamboogle": "bamboogle_test",
}
SEED, DEV_EACH, TEST_EACH = 20262601, 250, 500


def cmd_download(a) -> None:
    from huggingface_hub import hf_hub_download

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, f in FILES.items():
        p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(out))
        print(key, p, flush=True)


def load(raw: Path, key: str) -> list[dict]:
    rows = []
    for r in read_jsonl(raw / FILES[key]):
        golds = [g for g in (r.get("golden_answers") or []) if isinstance(g, str) and g.strip()]
        if r.get("question") and golds:
            rows.append({"id": f"{key}:{r['id']}", "question": r["question"], "golden_answers": golds, "source": key})
    return rows


def cmd_split(a) -> None:
    raw, out = Path(a.raw), Path(a.out)
    if (out / "split_card.json").exists() and not a.overwrite:
        sys.exit(f"{out / 'split_card.json'} 已存在：只划分一次。")
    rng = random.Random(a.seed)
    out.mkdir(parents=True, exist_ok=True)
    card: dict = {
        "seed": a.seed,
        "repo": REPO,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": {},
        "sets": {},
    }
    dev, pool = [], []
    for key in ("nq_train", "hotpotqa_train"):
        rows = sorted(load(raw, key), key=lambda r: r["id"])
        card["files"][key] = sha256_file(raw / FILES[key])
        rng.shuffle(rows)
        dev += rows[:DEV_EACH]
        pool += rows[DEV_EACH:]
    rng.shuffle(pool)
    for name, rows in (("dev", dev), ("train_pool", pool)):
        write_jsonl(out / f"{name}.jsonl", rows)
        card["sets"][name] = {"n": len(rows), "ids_sha256": sha256_ids(r["id"] for r in rows)}
    for name, key in TEST_SETS.items():
        rows = sorted(load(raw, key), key=lambda r: r["id"])
        card["files"][key] = sha256_file(raw / FILES[key])
        pick = rows if len(rows) <= TEST_EACH else rng.sample(rows, TEST_EACH)
        write_jsonl(out / f"test_{name}.jsonl", pick)
        card["sets"][f"test_{name}"] = {
            "n": len(pick),
            "of": len(rows),
            "ids_sha256": sha256_ids(r["id"] for r in pick),
        }
    card["rule"] = "test_* 只在 R3 读取一次；R0–R2 只用 dev 与 train_pool。"
    write_json(out / "split_card.json", card)
    for k, v in card["sets"].items():
        print(k, v)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.data")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("download")
    s.add_argument("--out", default="data/raw")
    s.set_defaults(fn=cmd_download)
    s = sub.add_parser("split")
    s.add_argument("--raw", default="data/raw")
    s.add_argument("--out", default="data/splits")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_split)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
