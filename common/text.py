"""文本规范化工具：标题比较、缓存键、分词。W23 / W24 共用。"""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"\w+", re.UNICODE)


def norm_title(title: str) -> str:
    """标题比较用的规范化：NFC、去首尾空白、合并连续空白。不改大小写。"""
    return " ".join(unicodedata.normalize("NFC", title).split())


def normalize_query(query: str) -> str:
    """缓存键用的查询规范化：NFC、小写、合并空白。"""
    return " ".join(unicodedata.normalize("NFC", query).lower().split())


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())
