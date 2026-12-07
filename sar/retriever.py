"""检索：客户端（训练进程里用）+ 测试用的假检索器。

BM25 跑在单独的 HTTP 服务里（sar/retrieval_server.py，独立的 pyserini 虚拟环境），和 Search-R1 一样把检索做成服务：
pyserini 依赖 Java 和一批旧包，与训练用的 torch / transformers 隔开，互不影响版本。
客户端按（规范化查询, k）缓存到 sqlite，同一查询只检索一次。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from pathlib import Path

from common.text import normalize_query, tokens


class HTTPRetriever:
    def __init__(self, url: str = "http://127.0.0.1:8765", cache: str | Path | None = None, timeout: float = 120):
        self.url, self.timeout = url.rstrip("/"), timeout
        info = self._get("/info")
        self.tag = info["tag"]
        self._db = None
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            self._lock = threading.Lock()
            self._db = sqlite3.connect(str(cache), check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, hits TEXT)")
        self.hits = self.misses = 0

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _post(self, path: str, obj: dict) -> dict:
        req = urllib.request.Request(
            self.url + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _key(self, q: str, k: int) -> str:
        return json.dumps([self.tag, k, normalize_query(q)], ensure_ascii=False)

    def search_batch(self, queries: list[str], k: int = 3) -> list[list[dict]]:
        out: list[list[dict] | None] = [None] * len(queries)
        todo = []
        for i, q in enumerate(queries):
            if self._db is not None:
                with self._lock:
                    row = self._db.execute("SELECT hits FROM cache WHERE key = ?", (self._key(q, k),)).fetchone()
                if row:
                    out[i] = json.loads(row[0])
                    self.hits += 1
                    continue
            todo.append(i)
        if todo:
            self.misses += len(todo)
            res = self._post("/retrieve", {"queries": [queries[i] for i in todo], "topk": k})["results"]
            for i, hits in zip(todo, res, strict=True):
                out[i] = hits
                if self._db is not None:
                    with self._lock:
                        self._db.execute(
                            "INSERT OR REPLACE INTO cache VALUES (?, ?)", (self._key(queries[i], k), json.dumps(hits))
                        )
            if self._db is not None:
                with self._lock:
                    self._db.commit()
        return out  # type: ignore[return-value]


class FakeRetriever:
    """测试用：按词重叠打分，标题词权重加倍。"""

    tag = "fake"

    def __init__(self, docs: list[dict]):
        self.docs = docs
        self._t = [(set(tokens(d["title"])), set(tokens(d["text"]))) for d in docs]

    def search_batch(self, queries: list[str], k: int = 3) -> list[list[dict]]:
        out = []
        for q in queries:
            qt = set(tokens(q))
            order = sorted(
                range(len(self.docs)), key=lambda i: (-(2 * len(qt & self._t[i][0]) + len(qt & self._t[i][1])), i)
            )
            out.append(
                [
                    {"id": self.docs[i].get("id", str(i)), "title": self.docs[i]["title"], "text": self.docs[i]["text"]}
                    for i in order[:k]
                ]
            )
        return out
