"""Search-R1 的提示词与检索结果格式。

见 docs/R0_运行说明.md 第 2 节；与原仓库 PeterGriffinJin/Search-R1 相同的写法。
"""

from __future__ import annotations

TEMPLATE = (
    "Answer the given question. You must conduct reasoning inside <think> and </think> first every time you "
    "get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by "
    "<search> query </search> and it will return the top searched results between <information> and "
    "</information>. You can search as many times as your want. If you find no further external knowledge "
    "needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. "
    "For example, <answer> Beijing </answer>. Question: {question}\n"
)
STOP_STRINGS = ["</search>", "</answer>"]
PROMPT_TAG = "search_r1_v1"


def user_message(question: str) -> list[dict[str, str]]:
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    return [{"role": "user", "content": TEMPLATE.format(question=q)}]


def format_docs(hits: list[dict]) -> str:
    """Search-R1 的写法：Doc i(Title: 标题) 正文，每篇一行。"""
    return "".join(f"Doc {i}(Title: {h['title']}) {h['text']}\n" for i, h in enumerate(hits, 1))


def information_block(hits: list[dict]) -> str:
    return f"\n\n<information>{format_docs(hits).strip()}</information>\n\n"
