"""多轮检索 Agent 的轨迹采样（Search-R1 的循环）。

每一轮，对所有还没结束的轨迹批量生成，直到出现 </search> 或 </answer>（或结束符、或本轮 token 上限）：
  * 出现 </answer>：结束，状态 answered；
  * 出现 </search>：取最后一个 <search>…</search> 的查询去检索前 k 篇，把 <information>…</information>
    接在后面，继续下一轮；
  * 都没有、但正常结束：no_answer；本轮生成到 token 上限仍没结束：truncated；
  * 已经搜过 max_search 次又要搜：no_answer（预算用完）；整条长度超过 max_total：too_long。
轨迹按“段”记录 token：模型生成的段（训练时算损失），注入的检索段（训练时遮蔽）。

Policy 接口（sar/hf_policy.py 是真实现，tests 里有假实现）：
    policy.encode(text) -> list[int]; policy.decode(ids) -> str
    policy.generate(contexts: list[list[int]], max_new_tokens, sample, temperature) -> list[(new_ids, ended)]
      ended = 以停止串或结束符正常结束（而不是被 token 上限截断）
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .metrics import last_answer, last_search
from .prompt import information_block

DEFAULTS = {"max_search": 4, "max_turn_tokens": 500, "max_info_tokens": 500, "max_total": 4096, "topk": 3}


@dataclass
class Traj:
    qid: str
    question: str
    golds: list[str]
    prompt_ids: list[int]
    segs: list[tuple[list[int], bool]] = field(default_factory=list)  # (token ids, 是否模型生成)
    status: str = "running"
    queries: list[str] = field(default_factory=list)
    answer: str | None = None
    sample: int = 0

    def context(self) -> list[int]:
        out = list(self.prompt_ids)
        for ids, _ in self.segs:
            out += ids
        return out

    def n_model_tokens(self) -> int:
        return sum(len(ids) for ids, m in self.segs if m)

    def record(self, decode) -> dict:
        d = asdict(self)
        d.pop("prompt_ids")
        d["segs"] = [{"model": m, "text": decode(ids), "n": len(ids)} for ids, m in self.segs]
        d["n_search"] = len(self.queries)
        d["n_model_tokens"] = self.n_model_tokens()
        return d


def _info_ids(policy, hits: list[dict], max_info: int) -> list[int]:
    ids = policy.encode(information_block(hits))
    if len(ids) <= max_info:
        return ids
    tail = policy.encode("</information>\n\n")
    return ids[: max_info - len(tail)] + tail


def run(
    policy, retriever, items: list[dict], prompt_fn, n: int = 1, sample: bool = False, temperature: float = 1.0, **cfg
) -> list[Traj]:
    """items: 每条有 id、question、golden_answers。返回 len(items) * n 条轨迹（同一题的 n 条相邻）。"""
    c = {**DEFAULTS, **cfg}
    trajs = []
    for it in items:
        p = policy.prompt_ids(prompt_fn(it["question"]))
        for s in range(n):
            trajs.append(Traj(it["id"], it["question"], list(it["golden_answers"]), p, sample=s))
    while True:
        active = [t for t in trajs if t.status == "running"]
        if not active:
            break
        outs = policy.generate([t.context() for t in active], c["max_turn_tokens"], sample, temperature)
        searching: list[tuple[Traj, str]] = []
        for t, (ids, ended) in zip(active, outs, strict=True):
            t.segs.append((list(ids), True))
            text = policy.decode(ids)
            if not ended:
                t.status = "truncated"
            elif "</answer>" in text:
                t.status, t.answer = "answered", last_answer(text)
            elif "</search>" in text:
                q = last_search(text) or ""
                if len(t.queries) >= c["max_search"] or not q:
                    t.status = "no_answer"
                else:
                    t.queries.append(q)
                    searching.append((t, q))
            else:
                t.status = "no_answer"
        if searching:
            hits = retriever.search_batch([q for _, q in searching], c["topk"])
            for (t, _), h in zip(searching, hits, strict=True):
                t.segs.append((_info_ids(policy, h, c["max_info_tokens"]), False))
                if len(t.context()) + c["max_turn_tokens"] > c["max_total"]:
                    t.status = "too_long"
    return trajs
