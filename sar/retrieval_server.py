"""BM25 检索服务（在独立的 pyserini 虚拟环境里运行，见 docs/R0_运行说明.md）。

    python -m sar.retrieval_server --index wikipedia-dpr-100w --port 8765 --threads 8

语料：2018 年维基百科、DPR 的 100 词切分（约 2,100 万段，与 Search-R1 的 wiki-18 相同来源）。
pyserini 的现成 Lucene 索引第一次运行时自动下载到 ~/.cache/pyserini（请放在 WSL 自己的磁盘上）。
只依赖标准库 + pyserini，不需要 fastapi。
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def parse_contents(raw: str) -> tuple[str, str]:
    """pyserini 的 wikipedia-dpr-100w 每篇原文是 JSON，contents = '"标题"\\n正文'。"""
    try:
        contents = json.loads(raw).get("contents", raw)
    except (ValueError, AttributeError):
        contents = raw
    title, _, text = contents.partition("\n")
    return title.strip().strip('"'), text.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="wikipedia-dpr-100w")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher.from_prebuilt_index(a.index)
    tag = f"bm25@{a.index}"
    print(f"loaded {tag}: {searcher.num_docs} docs", flush=True)

    def retrieve(queries: list[str], k: int) -> list[list[dict]]:
        qids = [str(i) for i in range(len(queries))]
        res = searcher.batch_search(queries, qids, k=k, threads=a.threads)
        out = []
        for qid in qids:
            hits = []
            for h in res.get(qid, []):
                title, text = parse_contents(searcher.doc(h.docid).raw())
                hits.append({"id": h.docid, "title": title, "text": text, "score": round(float(h.score), 4)})
            out.append(hits)
        return out

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/info":
                self._send({"tag": tag, "num_docs": searcher.num_docs})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            if self.path != "/retrieve":
                return self._send({"error": "not found"}, 404)
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send({"results": retrieve(req["queries"], int(req.get("topk", 3)))})

        def log_message(self, *args):
            pass

    print(f"serving on http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
