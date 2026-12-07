"""答案抽取与评分：EM / F1 与 Search-R1、FlashRAG 相同（SQuAD 归一化，多个标准答案取最好的一个）。"""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
_SEARCH = re.compile(r"<search>(.*?)</search>", re.S)
ABSTAIN = {"unknown", "insufficient information", "cannot be determined", "no answer"}


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str | None, golds: list[str]) -> bool:
    if not pred:
        return False
    p = normalize_answer(pred)
    return any(p == normalize_answer(g) for g in golds)


def f1(pred: str | None, golds: list[str]) -> float:
    if not pred:
        return 0.0
    best = 0.0
    pt = normalize_answer(pred).split()
    for g in golds:
        gt = normalize_answer(g).split()
        same = sum((Counter(pt) & Counter(gt)).values())
        if same:
            p, r = same / len(pt), same / len(gt)
            best = max(best, 2 * p * r / (p + r))
    return best


def is_abstain(pred: str | None) -> bool:
    return pred is not None and normalize_answer(pred) in ABSTAIN


def last_answer(text: str) -> str | None:
    """最后一个 <answer>…</answer> 的内容（去首尾空白）；没有则 None。"""
    m = _ANSWER.findall(text)
    return m[-1].strip() if m else None


def last_search(text: str) -> str | None:
    m = _SEARCH.findall(text)
    return m[-1].strip() if m else None
