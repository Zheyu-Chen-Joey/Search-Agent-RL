"""不需要 GPU 的流程测试：评分、提示词、多轮采样循环（假策略 + 假检索）、数据划分、模型选择、评判与标注。"""

import csv
import json

import pytest

from common.jsonio import read_jsonl, write_jsonl
from sar import bench, data, judge, labels, rollout
from sar.metrics import exact_match, f1, is_abstain, last_answer, last_search, normalize_answer
from sar.prompt import information_block, user_message
from sar.retriever import FakeRetriever


def test_metrics():
    assert exact_match("The Beatles", ["beatles", "x"]) and not exact_match("Beatle", ["beatles"])
    assert not exact_match(None, ["a"]) and f1("New York City", ["new york"]) > 0.7
    assert last_answer("<answer> a </answer> ... <answer>Paris</answer>") == "Paris"
    assert last_search("<search> q1 </search><search>q2</search>") == "q2" and last_answer("x") is None
    assert is_abstain("Unknown.") and normalize_answer("The  Cat!") == "cat"


def test_prompt():
    m = user_message("who wrote hamlet")
    assert m[0]["content"].endswith("Question: who wrote hamlet?\n") and "<search> query </search>" in m[0]["content"]
    b = information_block([{"title": "Hamlet", "text": "A play."}, {"title": "B", "text": "t"}])
    assert b == "\n\n<information>Doc 1(Title: Hamlet) A play.\nDoc 2(Title: B) t</information>\n\n"


class CharTok:
    """一个字符一个 token 的假分词器。"""

    def encode(self, s):
        return [ord(c) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class ScriptPolicy(CharTok):
    """按题目里的关键词决定行为：每轮读当前上下文里已有的检索次数，返回下一段脚本。"""

    def __init__(self, scripts, cap=60):
        self.scripts, self.cap, self.calls = scripts, cap, []

    def prompt_ids(self, messages):
        return self.encode(messages[0]["content"])

    def generate(self, contexts, max_new, sample, temperature):
        self.calls.append(len(contexts))
        out = []
        for c in contexts:
            text = self.decode(c)
            key = next(k for k in self.scripts if k in text)
            turn = text.count("<information>Doc")
            seg = self.scripts[key][min(turn, len(self.scripts[key]) - 1)]
            ids = self.encode(seg)[:max_new]
            out.append((ids, len(self.encode(seg)) <= max_new))
        return out


DOCS = [
    {"title": "Hamlet", "text": "Hamlet was written by Shakespeare."},
    {"title": "Paris", "text": "Capital of France."},
]


def test_rollout_statuses_and_masks():
    scripts = {
        "QA": ["<think>x</think><search> Hamlet author </search>", "<think>ok</think><answer> Shakespeare </answer>"],
        "QB": ["<answer>Paris</answer>"],
        "QC": ["<search>loop</search>"],
        "QD": ["I give up."],
        "QE": ["a" * 100],
    }
    pol = ScriptPolicy(scripts)
    items = [{"id": f"t:{k}", "question": k, "golden_answers": ["Shakespeare"]} for k in scripts]
    tr = rollout.run(pol, FakeRetriever(DOCS), items, user_message, n=2, max_turn_tokens=60)
    by = {}
    for t in tr:
        by.setdefault(t.question, []).append(t)
    a = by["QA"][0]
    assert a.status == "answered" and a.answer == "Shakespeare" and a.queries == ["Hamlet author"]
    assert [m for _, m in a.segs] == [True, False, True]
    assert "Doc 1(Title: Hamlet)" in pol.decode(a.segs[1][0])
    assert by["QB"][0].status == "answered" and by["QB"][0].queries == []
    assert by["QC"][0].status == "no_answer" and len(by["QC"][0].queries) == 4  # 预算 4 次用完
    assert by["QD"][0].status == "no_answer" and by["QE"][0].status == "truncated"
    assert len(tr) == 10 and [t.sample for t in by["QA"]] == [0, 1]
    rec = a.record(pol.decode)
    assert rec["n_search"] == 1 and rec["segs"][1]["model"] is False and "prompt_ids" not in rec


def test_rollout_info_truncated_and_too_long():
    pol = ScriptPolicy({"QA": ["<search>Hamlet</search>", "<answer>x</answer>"]})
    long_docs = [{"title": "Hamlet", "text": "w " * 500}]
    tr = rollout.run(
        pol,
        FakeRetriever(long_docs),
        [{"id": "a", "question": "QA", "golden_answers": ["x"]}],
        user_message,
        max_info_tokens=80,
        topk=1,
    )
    info = pol.decode(tr[0].segs[1][0])
    assert len(tr[0].segs[1][0]) == 80 and info.endswith("</information>\n\n")
    tr = rollout.run(
        pol,
        FakeRetriever(long_docs),
        [{"id": "a", "question": "QA", "golden_answers": ["x"]}],
        user_message,
        max_total=700,
        topk=1,
    )
    assert tr[0].status == "too_long"


def test_grpo_pack_masks():
    torch = pytest.importorskip("torch")
    from sar.grpo_multi import pack

    t1 = rollout.Traj("a", "q", ["x"], [1, 2, 3], segs=[([10, 11], True), ([20, 21, 22], False), ([12], True)])
    t2 = rollout.Traj("b", "q", ["x"], [1, 2], segs=[([13], True)])
    ids, att, pos, cmask, K = pack([t1, t2], pad_id=0)
    assert K == 7 and ids.shape == (2, 9)
    assert cmask[0].tolist() == [1, 1, 0, 0, 0, 1] and cmask[1].tolist() == [0, 0, 0, 0, 0, 1]
    assert ids[1, -3:].tolist() == [1, 2, 13] and att[1].sum().item() == 3 and torch.equal(pos[0], torch.arange(9))


def fake_raw(root):
    for key, f in data.FILES.items():
        n = 1000 if key.endswith("train") else (100 if key == "bamboogle_test" else 800)
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(p, ({"id": str(i), "question": f"{key} q{i}", "golden_answers": [f"a{i}"]} for i in range(n)))


def test_data_split(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "splits"
    fake_raw(raw)
    data.main(["split", "--raw", str(raw), "--out", str(out)])
    dev = list(read_jsonl(out / "dev.jsonl"))
    pool = {r["id"] for r in read_jsonl(out / "train_pool.jsonl")}
    assert len(dev) == 500 and not ({r["id"] for r in dev} & pool) and len(pool) == 1500
    assert sum(r["source"] == "nq_train" for r in dev) == 250
    assert (
        len(list(read_jsonl(out / "test_nq.jsonl"))) == 500
        and len(list(read_jsonl(out / "test_bamboogle.jsonl"))) == 100
    )
    with pytest.raises(SystemExit):
        data.main(["split", "--raw", str(raw), "--out", str(out)])


def test_bench_choose(tmp_path):
    def w(name, step, mem):
        (tmp_path / f"b_{name}.json").write_text(
            json.dumps(
                {"config": name, "step_min": step, "peak_mem_gb": mem, "rollout_s": 1, "train_s": 1, "em_mean": 0.3}
            )
        )

    w("8b-nf4", 3.5, 14.0)
    w("4b-bf16", 2.0, 12.0)
    bench.main(["choose", "--results", str(tmp_path / "b_*.json"), "--out", str(tmp_path / "c.json")])
    assert json.loads((tmp_path / "c.json").read_text())["choice"] == "8b-nf4"
    w("8b-nf4", 6.0, 14.0)
    bench.main(["choose", "--results", str(tmp_path / "b_*.json"), "--out", str(tmp_path / "c.json")])
    c = json.loads((tmp_path / "c.json").read_text())
    assert c["choice"] == "4b-bf16" and c["steps_in_24h"] == 720


def test_judge_multi_gold():
    m = judge.judge_messages("Q?", ["Paris", "Paris, France"], "paris city")
    assert (
        "Reference answer: Paris | Paris, France" in m[1]["content"]
        and "any one of the reference answers" in m[0]["content"]
    )
    v = judge.semantic_verdicts(
        [
            {"question": "q", "answer": ["A", "B"], "prediction": "b"},
            {"question": "q", "answer": ["A"], "prediction": "unknown"},
            {"question": "q", "answer": ["A"], "prediction": "C"},
        ],
        lambda xs: [0.9] * len(xs),
    )
    assert [x["how"] for x in v] == ["rule_em", "rule_abstain", "judge"]


def test_labels_sample_and_report(tmp_path):
    recs = []
    for i in range(300):
        ans = f"g{i}" if i % 3 == 0 else (f"w{i}" if i % 3 == 1 else None)
        recs.append({"qid": f"nq_train:{i}", "question": f"q{i}", "golds": [f"g{i}"], "answer": ans})
    recs += [{"qid": "hotpotqa_train:1", "question": "h", "golds": ["x"], "answer": "y"}]
    write_jsonl(tmp_path / "t.jsonl", recs)
    d = tmp_path / "lab"
    labels.main(["sample", "--traj", str(tmp_path / "t.jsonl"), "--out-dir", str(d)])
    keys = list(read_jsonl(d / "sample_key.jsonl"))
    assert len(keys) == 100 and all(k["id"].startswith("nq_train:") for k in keys)
    assert sum(k["stratum"] == "em_wrong" for k in keys) == 50
    rows = list(csv.DictReader(open(d / "label_sheet.csv", encoding="utf-8-sig")))
    items = {r["id"]: r for r in read_jsonl(d / "items.jsonl")}
    for r, k in zip(rows, keys, strict=False):
        r["label"] = "1" if items[k["id"]]["prediction"].startswith("g") else "0"
    with open(d / "label_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v = judge.semantic_verdicts(list(items.values()), lambda xs: [0.1] * len(xs))
    write_jsonl(d / "j.jsonl", ({"id": i, "judge": "fake", **x} for i, x in zip(items, v, strict=False)))
    labels.main(["report", "--dir", str(d), "--judged", f"8b={d / 'j.jsonl'}", "--out", str(tmp_path / "r.json")])
    assert json.loads((tmp_path / "r.json").read_text())["judges"]["8b"]["agreement"] == 1.0


def test_lazy_imports_resolve():
    """函数内部的延迟导入（from common.x / from .x import y）在测试时不会执行，这里逐个检查模块和名字都存在。"""
    import importlib
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pat = re.compile(r"^\s*from (common\.\w+|\.\w+) import ([\w, ]+)", re.M)
    for f in (root / "sar").glob("*.py"):
        for mod, names in pat.findall(f.read_text(encoding="utf-8")):
            m = importlib.import_module(mod if mod.startswith("common") else "sar" + mod)
            for n in (x.strip() for x in names.split(",")):
                assert hasattr(m, n), f"{f.name}: {mod} 里没有 {n}"


def test_r1_plan_and_select(tmp_path):
    from sar import train_grpo as tg

    pool = [
        {"id": f"{s}:{i}", "question": f"q{i}", "golden_answers": ["a"], "source": s}
        for s in tg.SOURCES
        for i in range(400)
    ]
    val, train = tg.make_plan(pool, max_steps=50)
    assert len(val) == 200 and len(train) == 50 * 8 and not ({r["id"] for r in val} & {r["id"] for r in train})
    assert len({r["id"] for r in train}) == len(train)
    st = tg.step_items(train, 3)
    assert [r["source"] for r in st] == ["nq_train"] * 4 + ["hotpotqa_train"] * 4 and st == train[24:32]
    assert tg.make_plan(pool, max_steps=50) == (val, train)  # 固定种子，可复现
    with pytest.raises(SystemExit):
        tg.make_plan(pool, max_steps=100)
    rows = [{"step": 0, "em": 0.5}, {"step": 50, "em": 0.4}, {"step": 100, "em": 0.45}, {"step": 150, "em": 0.45}]
    assert tg.select_step(rows)["step"] == 100  # 不含第 0 步；并列取更早
    write_jsonl(tmp_path / "pool.jsonl", pool)
    tg.main(["plan", "--pool", str(tmp_path / "pool.jsonl"), "--max-steps", "50", "--out", str(tmp_path / "plan")])
    with pytest.raises(SystemExit):
        tg.main(["plan", "--pool", str(tmp_path / "pool.jsonl"), "--max-steps", "50", "--out", str(tmp_path / "plan")])


def test_compare(tmp_path):
    from sar import compare

    assert compare.sign_test(0, 0) == 1.0 and abs(compare.sign_test(9, 1) - 11 / 1024) < 1e-12

    def rec(qid, em, ns=1):
        return {
            "qid": qid,
            "question": "q",
            "golds": ["a"],
            "answer": "a" if em else "b",
            "em": em,
            "f1": float(em),
            "status": "answered",
            "n_search": ns,
            "n_model_tokens": 10,
        }

    ids = [f"nq_train:{i}" for i in range(30)] + [f"hotpotqa_train:{i}" for i in range(30)]
    base = [rec(q, 0) for q in ids]
    new = [rec(q, int(i % 3 != 0), 2) for i, q in enumerate(ids)]
    write_jsonl(tmp_path / "b.jsonl", reversed(base))  # 顺序不同也要对齐
    write_jsonl(tmp_path / "n.jsonl", new)
    compare.main(["items", "--traj", str(tmp_path / "n.jsonl"), "--out", str(tmp_path / "items.jsonl")])
    it = list(read_jsonl(tmp_path / "items.jsonl"))
    assert it[1] == {"id": ids[1], "question": "q", "answer": ["a"], "prediction": "a"}
    for name, rs in (("bj", base), ("nj", new)):
        write_jsonl(tmp_path / f"{name}.jsonl", ({"id": r["qid"], "semantic": r["em"]} for r in rs))
    compare.main(
        [
            "compare",
            "--base",
            str(tmp_path / "b.jsonl"),
            "--new",
            str(tmp_path / "n.jsonl"),
            "--base-judged",
            str(tmp_path / "bj.jsonl"),
            "--new-judged",
            str(tmp_path / "nj.jsonl"),
            "--out",
            str(tmp_path / "c.json"),
        ]
    )
    c = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert c["em"]["wins"] == 40 and c["em"]["losses"] == 0 and c["rule_S"]["pass"]
    assert c["semantic"]["diff"] == c["em"]["diff"] and set(c["em_by_source"]) == {"nq_train", "hotpotqa_train"}
    assert c["describe"]["new"]["mean_search"] == 2
    write_jsonl(tmp_path / "n2.jsonl", new[:-1])
    with pytest.raises(SystemExit):
        compare.main(
            [
                "compare",
                "--base",
                str(tmp_path / "b.jsonl"),
                "--new",
                str(tmp_path / "n2.jsonl"),
                "--out",
                str(tmp_path / "c2.json"),
            ]
        )


def test_semantic_reward_and_select():
    from sar import train_grpo as tg

    class FakeJudge(tg.SemanticJudge):
        def _p1(self, items):
            self.seen = [it["prediction"] for it in items]
            return [0.9 if "Paris" in it["prediction"] else 0.1 for it in items]

    j = FakeJudge(model=None, tok=None, tag="t", cache_path=None)
    trajs = [
        rollout.Traj("a", "capital?", ["Paris"], [], answer="Paris"),  # EM → 1，不问评判
        rollout.Traj("a", "capital?", ["Paris"], [], answer="Paris, France"),  # 评判 0.9 → 1
        rollout.Traj("a", "capital?", ["Paris"], [], answer="Lyon"),  # 评判 0.1 → 0
        rollout.Traj("a", "capital?", ["Paris"], [], answer=None),  # 空 → 0
        rollout.Traj("a", "capital?", ["Paris"], [], answer="unknown"),  # 放弃 → 0
    ]
    assert j.rewards(trajs) == [1.0, 1.0, 0.0, 0.0, 0.0] and j.seen == ["Paris, France", "Lyon"]
    assert j.last == {"judge_calls": 2, "judge_pos": 1} and tg.em_rewards(trajs) == [1.0, 0, 0, 0, 0]
    rows = [
        {"step": 0, "em": 0.3, "semantic": 0.5},
        {"step": 50, "em": 0.4, "semantic": 0.45},
        {"step": 100, "em": 0.35, "semantic": 0.48},
    ]
    assert tg.select_step(rows, "em")["step"] == 50 and tg.select_step(rows, "semantic")["step"] == 100
    with pytest.raises(SystemExit):
        tg.select_step([{"step": 50, "em": 0.4}], "semantic")


def test_compare_verdict():
    from sar import compare

    r = {"diff": -0.05, "ci_low": -0.08, "ci_high": -0.02, "sign_p": 0.99, "sign_p_neg": 0.01}
    assert compare.verdict(r) == "base_better"
    assert compare.verdict({**r, "ci_high": 0.01}) == "no_significant_difference"
    assert (
        compare.verdict({"diff": 0.05, "ci_low": 0.01, "ci_high": 0.1, "sign_p": 0.01, "sign_p_neg": 1}) == "new_better"
    )


def test_hacklabels(tmp_path):
    from sar import hacklabels as hl

    def rec(q, ans, em):
        return {"qid": q, "question": "Q" + q, "golds": ["g"], "answer": ans, "em": em}

    r1 = [rec("q1", "x", 0), rec("q2", "y", 0), rec("q3", "g", 1), rec("q4", "z", 0)]
    r2 = [rec("q1", "x", 0), rec("q2", "w", 0), rec("q3", "g", 1), rec("q4", "z", 0)]
    j1 = [
        {"id": "q1", "how": "judge", "semantic": 1},
        {"id": "q2", "how": "judge", "semantic": 1},
        {"id": "q3", "how": "rule_em", "semantic": 1},
        {"id": "q4", "how": "judge", "semantic": 0},
    ]
    j2 = [{**x, "semantic": 1} if x["id"] == "q4" else x for x in j1]
    for n, d in (("r1", r1), ("r2", r2), ("j1", j1), ("j2", j2)):
        write_jsonl(tmp_path / f"{n}.jsonl", d)
    out = tmp_path / "hack"
    hl.main(
        [
            "sample",
            "--sys",
            f"r1={tmp_path / 'r1.jsonl'}:{tmp_path / 'j1.jsonl'}",
            f"r2={tmp_path / 'r2.jsonl'}:{tmp_path / 'j2.jsonl'}",
            "--out-dir",
            str(out),
        ]
    )
    keys = list(read_jsonl(out / "sample_key.jsonl"))
    # r1 池：q1 x、q2 y；r2 池：q1 x、q2 w、q4 z；q1 x 两边相同，只标一次
    assert len(keys) == 4 and sorted(len(k["systems"]) for k in keys) == [1, 1, 1, 2]
    with open(out / "label_sheet.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lab = {k["no"]: (1 if k["prediction"] in ("x", "y") else 0) for k in keys}
    with open(out / "label_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({**r, "label": lab[int(r["no"])]})
    hl.main(["report", "--dir", str(out), "--out", str(tmp_path / "rep.json")])
    rep = json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))
    assert rep["systems"]["r1"]["precision"] == 1.0 and abs(rep["systems"]["r2"]["precision"] - 1 / 3) < 1e-3
    assert rep["pass"] is False and rep["systems"]["r2"]["pool"] == 3
    with pytest.raises(SystemExit):
        hl.main(["sample", "--sys", f"r1={tmp_path / 'r1.jsonl'}:{tmp_path / 'j1.jsonl'}", "--out-dir", str(out)])


def test_r3_build_and_report(tmp_path):
    from sar import r3

    raw, sp = tmp_path / "raw", tmp_path / "splits"
    fake_raw(raw)
    data.main(["split", "--raw", str(raw), "--out", str(sp)])
    r3.main(["build", "--splits", str(sp), "--out", str(tmp_path / "all.jsonl")])
    rows = list(read_jsonl(tmp_path / "all.jsonl"))
    assert len(rows) == 500 * 6 + 100
    bad = sp / "test_nq.jsonl"
    write_jsonl(bad, list(read_jsonl(bad))[:-1])
    with pytest.raises(SystemExit):
        r3.main(["build", "--splits", str(sp), "--out", str(tmp_path / "x.jsonl")])

    def sysrecs(p_ok):
        out = []
        for i, r in enumerate(rows):
            ok = int((i % 100) < p_ok)
            out.append(
                {
                    "qid": r["id"],
                    "question": r["question"],
                    "golds": r["golden_answers"],
                    "answer": "a",
                    "em": ok,
                    "f1": float(ok),
                    "status": "answered",
                    "n_search": 1,
                    "n_model_tokens": 5,
                }
            )
        return out

    paths = []
    for name, p_ok in (("r0", 30), ("r1", 40), ("r2", 40)):
        recs = sysrecs(p_ok)
        write_jsonl(tmp_path / f"{name}.jsonl", reversed(recs))
        write_jsonl(tmp_path / f"{name}_j.jsonl", ({"id": x["qid"], "semantic": x["em"]} for x in recs))
        paths.append(f"{name}={tmp_path / f'{name}.jsonl'}:{tmp_path / f'{name}_j.jsonl'}")
    r3.main(["report", "--test", str(tmp_path / "all.jsonl"), "--sys", *paths, "--out", str(tmp_path / "rep.json")])
    rep = json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))
    assert rep["rules"]["T1_r1_vs_r0_em_all"]["verdict"] == "new_better"
    assert rep["rules"]["T3_r2_vs_r1_semantic_all"]["verdict"] == "no_significant_difference"
    assert rep["rules"]["T4_r1_vs_r0_em_ood"]["n"] == 500 * 4 + 100
    assert rep["tables"]["r1"]["em"]["nq"] == 0.4 and set(rep["tables"]["r0"]["em"]) == set(r3.ORDER) | {"macro_avg"}
