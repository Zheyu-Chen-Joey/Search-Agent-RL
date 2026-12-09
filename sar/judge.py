"""语义评判（复制自 Multihop-Agent-RL w24/judge.py，W24-R0 用人工盲标验证：14B j2 一致率 0.96、误判为对 0.058）。

本仓库的改动：标准答案可以有多个（FlashRAG 的 golden_answers），提示词里用 " | " 连起来，
并说明“与其中任一个意思相同即为 1”；所以要在 NQ 上重新验证一次（docs/R0_运行说明.md）。

原说明：

流程（设计文档 R0「评判的做法」）：
  放弃或空答案 → 0；EM 判对 → 1；其余交给评判模型。
评判模型只看（问题、标准答案、预测），关闭思考，读下一个 token 是 "1" 还是 "0" 的概率
（不采样、不解析文本，不会有“输出格式错误”）。p1 ≥ 0.5 判为对。结果按（评判标签、问题、标准答案、预测）缓存。

    # 给一批答案打分
    python -m sar.judge score --items runs/r0/labels/items.jsonl --model ... --out ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

from common.jsonio import read_jsonl, write_jsonl

from .metrics import exact_match, is_abstain

PROMPT_VERSION = "j2m"  # j2 + 多个标准答案
_J2 = (
    "You grade answers to multi-hop questions. Decide whether the predicted answer means the same as "
    "the reference answer, for this question.\n"
    "Output 1 if the prediction refers to the same entity, number, date or fact as the reference and is at "
    'least as specific as the reference. Extra details that are correct are fine ("Tehran, Iran" for '
    '"Tehran"). Different wording, spelling, abbreviations, singular or plural, a shorter or longer form '
    'of the same name of the same person or thing, and "ten" versus "10" all count as the same.\n'
    "Output 0 if any of these holds:\n"
    "- the prediction names a different entity, or picks the other side of a comparison;\n"
    "- the prediction is less specific than the reference: only a year when the reference is a full date, "
    "a broader group or category when the reference names a specific one, a number without the edition, "
    "title or unit the reference names;\n"
    "- the prediction is a different kind of thing than the question asks for (for example an "
    "institution or a person when the question asks for a place), such as an intermediate entity "
    "instead of the one the question finally asks about;\n"
    "- the reference has several parts and the prediction leaves one out or changes it;\n"
    "- the prediction lists several candidates or is too vague to answer the question.\n"
    "If unsure, output 0. Reply with a single digit: 1 or 0."
)
# j3 = j2 + 几个人造示例（不取自 W20-R1 或 W24 的标注题）
_J3 = _J2.replace(
    "If unsure, output 0. Reply",
    "Examples (reference -> prediction: grade):\n"
    '"Barack Hussein Obama II" -> "Barack Obama": 1\n'
    '"Paris" -> "Paris, France": 1\n'
    '"12 March 1985" -> "1985": 0\n'
    '"Mexican-American" -> "American": 0\n'
    '"Oxford, England" -> "University of Oxford": 0\n'
    '"France and Spain" -> "France": 0\n'
    '"William Henry Gates III" -> "Bill Gates": 1\n'
    "If unsure, output 0. Reply",
)
JUDGE_SYSTEM = {
    "j1": (
        "You grade answers to multi-hop questions. Decide whether the predicted answer means the same as "
        "the reference answer, for this question.\n"
        "Output 1 if the prediction refers to the same entity, number, date or fact as the reference, at a "
        'level of detail that answers the question. Extra details that are correct are fine ("Tehran, Iran" '
        'for "Tehran"). Different wording, spelling, abbreviations, singular or plural, a full name versus '
        'the common name of the same person, and "ten" versus "10" all count as the same.\n'
        "Output 0 if the prediction names a different entity, picks the other side of a comparison, gives an "
        "intermediate entity instead of the one the question finally asks for, gives only one of two required "
        "items, lists several candidates, or is too vague to answer the question. If unsure, output 0.\n"
        "Reply with a single digit: 1 or 0."
    ),
    "j2": _J2,
    "j3": _J3,
    "j2m": _J2.replace(
        "the reference answer, for this question.",
        'any one of the reference answers (separated by " | "), for this question.',
    ),
}


def _gold_text(gold) -> str:
    return " | ".join(gold) if isinstance(gold, list) else str(gold)


def judge_messages(question: str, gold, pred: str, version: str = PROMPT_VERSION) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM[version]},
        {
            "role": "user",
            "content": (
                f"Question: {question}\nReference answer: {_gold_text(gold)}\n"
                f"Predicted answer: {pred}\nSame meaning (1 or 0):"
            ),
        },
    ]


def semantic_verdicts(items: list[dict], p1_fn: Callable[[list[dict]], list[float]]) -> list[dict]:
    """items: 每条有 question、answer（标准答案）、prediction。返回每条的 how / p1 / semantic。"""
    out: list[dict] = [{} for _ in items]
    need = []
    for i, it in enumerate(items):
        pred = it.get("prediction") or ""
        if not pred.strip() or is_abstain(pred):
            out[i] = {"how": "rule_abstain", "p1": None, "semantic": 0}
        elif exact_match(pred, it["answer"] if isinstance(it["answer"], list) else [it["answer"]]):
            out[i] = {"how": "rule_em", "p1": None, "semantic": 1}
        else:
            need.append(i)
    if need:
        ps = p1_fn([items[i] for i in need])
        for i, p in zip(need, ps, strict=False):
            out[i] = {"how": "judge", "p1": round(float(p), 4), "semantic": int(p >= 0.5)}
    return out


class JudgeCache:
    def __init__(self, path: str | Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS judge (key TEXT PRIMARY KEY, p1 REAL)")

    @staticmethod
    def key(tag: str, it: dict) -> str:
        return json.dumps(
            [tag, it["question"], _gold_text(it["answer"]), (it.get("prediction") or "").strip()], ensure_ascii=False
        )

    def get(self, k: str) -> float | None:
        with self._lock:
            row = self._db.execute("SELECT p1 FROM judge WHERE key = ?", (k,)).fetchone()
        return None if row is None else row[0]

    def put(self, k: str, p: float) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO judge VALUES (?, ?)", (k, p))
            self._db.commit()


def cached(p1_fn: Callable[[list[dict]], list[float]], cache: JudgeCache | None, tag: str):
    if cache is None:
        return p1_fn

    def fn(items: list[dict]) -> list[float]:
        keys = [JudgeCache.key(tag, it) for it in items]
        got = [cache.get(k) for k in keys]
        miss = [i for i, g in enumerate(got) if g is None]
        if miss:
            new = p1_fn([items[i] for i in miss])
            for i, p in zip(miss, new, strict=False):
                got[i] = float(p)
                cache.put(keys[i], float(p))
        return got  # type: ignore[return-value]

    return fn


class HFJudge:
    """transformers 评判：一次前向，比较下一个 token 为 "1" 与 "0" 的概率。"""

    def __init__(
        self, model: str, revision: str | None, load_4bit: bool, batch_size: int = 8, version: str = PROMPT_VERSION
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.version, self.batch_size = torch, version, batch_size
        self.tag = f"{model}@{(revision or 'main')[:7]}|{version}"
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"torch_dtype": "auto", "device_map": "auto", "revision": revision}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.id1, self.id0 = one_zero_ids(self.tok)

    def p1(self, items: list[dict]) -> list[float]:
        return p1_scores(self.model, self.tok, items, self.version, self.batch_size)


def one_zero_ids(tok) -> tuple[int, int]:
    ids = [tok.encode(t, add_special_tokens=False) for t in ("1", "0")]
    if any(len(x) != 1 for x in ids):
        raise RuntimeError(f"'1' / '0' 不是单个 token：{ids}")
    return ids[0][0], ids[1][0]


def p1_scores(model, tok, items: list[dict], version: str = PROMPT_VERSION, batch_size: int = 8) -> list[float]:
    """一次前向，下一个 token 为 "1" 相对 "0" 的概率。HFJudge 与训练时的语义奖励（R2）共用这一个函数。

    tok 需要左填充；model 由调用方决定（R2 训练时是关掉 LoRA 的策略模型 = 底座）。
    """
    import torch

    from common.generate import chat_prompts

    id1, id0 = one_zero_ids(tok)
    texts = chat_prompts(tok, [judge_messages(it["question"], it["answer"], it["prediction"], version) for it in items])
    dev = next(model.parameters()).device
    out: list[float] = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        two = torch.stack([logits[:, id1], logits[:, id0]], dim=1)
        out += torch.softmax(two, dim=1)[:, 0].tolist()
    return out


# --------------------------------------------------------------------------- 一致率
def agreement(human: list[int], system: list[int]) -> dict:
    n = len(human)
    agree = sum(h == s for h, s in zip(human, system, strict=False))
    h0 = [s for h, s in zip(human, system, strict=False) if h == 0]
    h1 = [s for h, s in zip(human, system, strict=False) if h == 1]
    return {
        "n": n,
        "agree": agree,
        "agreement": round(agree / n, 4) if n else None,
        "human0": len(h0),
        "false_accept": sum(h0),  # 人判 0、评判判 1
        "false_accept_rate": round(sum(h0) / len(h0), 4) if h0 else None,
        "human1": len(h1),
        "false_reject": sum(1 for s in h1 if s == 0),
    }


def _make_p1(a) -> tuple[Callable, str]:
    j = HFJudge(a.model, a.revision, a.load_4bit, a.batch_size, a.prompt_version)
    cache = JudgeCache(a.cache) if a.cache else None
    return cached(j.p1, cache, j.tag), j.tag


def read_sheet(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cmd_score(a) -> None:
    items = list(read_jsonl(a.items))
    p1, tag = _make_p1(a)
    v = semantic_verdicts(items, p1)
    write_jsonl(a.out, ({"id": it["id"], "judge": tag, **x} for it, x in zip(items, v, strict=False)))
    n = len(items)
    print(
        f"{tag}: {n} 条，语义正确 {sum(x['semantic'] for x in v)}（{sum(x['semantic'] for x in v) / n:.4f}），"
        f"交给评判 {sum(x['how'] == 'judge' for x in v)}"
    )


def add_model_args(s) -> None:
    s.add_argument("--model", required=True)
    s.add_argument("--revision", default=None)
    s.add_argument("--load-4bit", action="store_true")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--prompt-version", default=PROMPT_VERSION, choices=sorted(JUDGE_SYSTEM))
    s.add_argument("--cache", default="runs/judge_cache.sqlite")


def main(argv: Iterable[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m w24.judge")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--items", required=True, help="jsonl：id、question、answer、prediction")
    s.add_argument("--out", required=True)
    add_model_args(s)
    s.set_defaults(fn=cmd_score)
    a = p.parse_args(list(argv) if argv is not None else None)
    if a.cache:
        Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
