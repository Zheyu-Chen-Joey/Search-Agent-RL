"""R1 / R2：多轮检索 Agent 的轨迹级 GRPO（单卡，8B NF4 + LoRA）。

    python -m sar.train_grpo plan  --pool data/splits/train_pool.jsonl --out runs/r1/plan
    python -m sar.train_grpo train --plan runs/r1/plan --ckpt checkpoints/r1 --run runs/r1 --steps 500
    python -m sar.train_grpo select --run runs/r1

每一步（规则与超参数见 docs/R1_运行说明.md）：
  1. 取训练顺序里的下一批 8 题（4 道 NQ + 4 道 HotpotQA，plan 阶段一次性定好），每题采样 5 条完整轨迹；
  2. 奖励 = EM（R1）；组内标准化得到优势；全对或全错的组没有信号，不参与反向；
  3. 损失只算模型生成的 token，<information> 检索段遮蔽；参考模型 = 关掉 LoRA 的同一个模型（k3 KL，β）；
  4. 每 save_every 步存一次可续跑的状态（LoRA 权重 + 优化器 + 步数），每 eval_every 步存一个 checkpoint，
     并在验证集（从训练池留出的 200 题，不参与训练）上贪心评测，用来选 checkpoint。开发集只在最后评一次。
中断后用同样的命令重跑即从最近的状态续上；每步的采样种子 = seed + step，续跑与不中断的结果一致（GPU 非确定性除外）。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from common.jsonio import read_jsonl, sha256_ids, write_json, write_jsonl

from . import rollout
from .metrics import exact_match
from .prompt import user_message

PLAN_SEED, VAL_EACH, Q_EACH = 20262701, 100, 4
SOURCES = ("nq_train", "hotpotqa_train")
LORA = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.0,
    "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
MODELS = {
    "8b-nf4": {"model": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218", "load_4bit": True},
    "4b-bf16": {"model": "Qwen/Qwen3-4B", "revision": None, "load_4bit": False},
}


# --------------------------------------------------------------------------- plan：一次性定好验证集与训练顺序
def make_plan(pool: list[dict], max_steps: int, seed: int = PLAN_SEED) -> tuple[list[dict], list[dict]]:
    """返回 (val, train_order)。

    val 每个来源 VAL_EACH 题；train_order 每 2*Q_EACH 条为一步：Q_EACH 道 NQ + Q_EACH 道 HotpotQA。
    """
    rng = random.Random(seed)
    by = {s: sorted((r for r in pool if r["source"] == s), key=lambda r: r["id"]) for s in SOURCES}
    val, order = [], {}
    for s in SOURCES:
        rows = by[s][:]
        rng.shuffle(rows)
        need = VAL_EACH + Q_EACH * max_steps
        if len(rows) < need:
            raise SystemExit(f"{s} 只有 {len(rows)} 题，不够 {need}")
        val += rows[:VAL_EACH]
        order[s] = rows[VAL_EACH:need]
    train = []
    for step in range(max_steps):
        for s in SOURCES:
            train += order[s][step * Q_EACH : (step + 1) * Q_EACH]
    return val, train


def step_items(train: list[dict], step: int) -> list[dict]:
    q = Q_EACH * len(SOURCES)
    return train[step * q : (step + 1) * q]


def cmd_plan(a) -> None:
    out = Path(a.out)
    if (out / "plan_card.json").exists():
        raise SystemExit(f"{out} 已有计划：训练顺序只定一次，不覆盖")
    pool = list(read_jsonl(a.pool))
    val, train = make_plan(pool, a.max_steps)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "val.jsonl", val)
    write_jsonl(out / "train_order.jsonl", train)
    card = {
        "seed": PLAN_SEED,
        "pool": a.pool,
        "max_steps": a.max_steps,
        "per_step": {s: Q_EACH for s in SOURCES},
        "val": {"n": len(val), "ids_sha256": sha256_ids(r["id"] for r in val)},
        "train_order": {"n": len(train), "ids_sha256": sha256_ids(r["id"] for r in train)},
        "rule": "val 从训练池留出，不参与训练，只用来选 checkpoint；开发集只在 R1 结束时评一次。",
    }
    write_json(out / "plan_card.json", card)
    print(json.dumps(card, ensure_ascii=False))


# --------------------------------------------------------------------------- 奖励
def em_rewards(trajs) -> list[float]:
    return [float(exact_match(t.answer, t.golds)) for t in trajs]


def judge_items(trajs) -> list[dict]:
    return [{"question": t.question, "answer": t.golds, "prediction": t.answer or ""} for t in trajs]


class SemanticJudge:
    """R2 的奖励：8B 底座当评判（R0 规则 J 验证过的 j2m）。

    底座 = 关掉 LoRA 的策略模型本身，不另外加载；放弃或空答案 → 0，EM 对 → 1，其余看 p1 ≥ 0.5。
    分数按（评判标签、问题、标准答案、预测）缓存在 sqlite，与 `python -m sar.judge score` 共用同一个缓存和标签。
    """

    def __init__(self, model, tok, tag: str, cache_path: str | None):
        from .judge import JudgeCache, cached

        self.model, self.tok, self.tag = model, tok, tag
        cache = JudgeCache(cache_path) if cache_path else None
        self.p1 = cached(self._p1, cache, tag)
        self.last = {"judge_calls": 0, "judge_pos": 0}

    def _p1(self, items: list[dict]) -> list[float]:
        from .judge import p1_scores

        was_training = self.model.training
        self.model.eval()
        with self.model.disable_adapter():
            out = p1_scores(self.model, self.tok, items, "j2m", 8)
        if was_training:
            self.model.train()
        return out

    def verdicts(self, items: list[dict]) -> list[dict]:
        from .judge import semantic_verdicts

        v = semantic_verdicts(items, self.p1)
        self.last = {
            "judge_calls": sum(x["how"] == "judge" for x in v),
            "judge_pos": sum(x["how"] == "judge" and x["semantic"] == 1 for x in v),
        }
        return v

    def rewards(self, trajs) -> list[float]:
        return [float(x["semantic"]) for x in self.verdicts(judge_items(trajs))]


REWARDS = ("em", "semantic")


# --------------------------------------------------------------------------- 选 checkpoint
def select_step(rows: list[dict], metric: str = "em") -> dict:
    """验证集上 metric（R1：EM；R2：8B 语义）最高的训练后 checkpoint（不含第 0 步）；并列取更早的一步。"""
    cand = [r for r in rows if r["step"] > 0]
    if not cand:
        raise SystemExit("还没有训练后的验证结果")
    if any(metric not in r for r in cand):
        raise SystemExit(f"验证结果里没有 {metric}")
    return max(cand, key=lambda r: (r[metric], -r["step"]))


def cmd_select(a) -> None:
    run = Path(a.run)
    rows = list(read_jsonl(run / "val_summary.jsonl"))
    best = select_step(rows, a.metric)
    base = next((r for r in rows if r["step"] == 0), None)
    res = {
        "step": best["step"],
        "adapter": best["adapter"],
        "metric": a.metric,
        "val_em": best["em"],
        "val_em_step0": base["em"] if base else None,
        "val_metric": best[a.metric],
        "val_metric_step0": base.get(a.metric) if base else None,
        "rule": f"验证集 {a.metric} 最高的训练后 checkpoint；并列取更早的一步",
        "curve": [
            {"step": r["step"], "em": r["em"], "semantic": r.get("semantic"), "mean_search": r["mean_search"]}
            for r in rows
        ],
    }
    write_json(run / "selected.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------- 训练
def free_cuda(torch) -> None:
    import gc

    gc.collect()
    torch.cuda.empty_cache()


class Trainer:
    def __init__(self, a):
        import torch

        from .hf_policy import HFPolicy
        from .retriever import HTTPRetriever

        self.a, self.torch = a, torch
        m = MODELS[a.config]
        self.pol = HFPolicy(m["model"], m["revision"], m["load_4bit"], lora=LORA, gen_batch=a.gen_batch, seed=a.seed)
        self.model = self.pol.model
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.ret = HTTPRetriever(a.retriever, cache=a.cache)
        self.judge = None
        if a.reward == "semantic":
            tag = f"{m['model']}@{(m['revision'] or 'main')[:7]}|j2m"
            self.judge = SemanticJudge(self.model, self.pol.tok, tag, a.judge_cache)
            self.reward = self.judge.rewards
        else:
            self.reward = em_rewards
        self.ckpt, self.run = Path(a.ckpt), Path(a.run)
        self.ckpt.mkdir(parents=True, exist_ok=True)
        (self.run / "val").mkdir(parents=True, exist_ok=True)
        self.rcfg = {"max_search": a.max_search}

    # ---- 状态
    def save_latest(self, step: int) -> None:
        tmp, cur, old = self.ckpt / "latest.tmp", self.ckpt / "latest", self.ckpt / "latest.old"
        shutil.rmtree(tmp, ignore_errors=True)
        self.model.save_pretrained(tmp)
        self.torch.save({"step": step, "opt": self.opt.state_dict()}, tmp / "trainer_state.pt")
        shutil.rmtree(old, ignore_errors=True)
        if cur.exists():
            cur.rename(old)
        tmp.rename(cur)
        shutil.rmtree(old, ignore_errors=True)

    def load_latest(self) -> int:
        cur = self.ckpt / "latest"
        if not (cur / "trainer_state.pt").exists():
            return 0
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sd = load_file(str(cur / "adapter_model.safetensors"), device="cuda:0")
        res = set_peft_model_state_dict(self.model, sd)
        bad = [k for k in getattr(res, "unexpected_keys", []) if "lora" in k]
        if bad:
            raise RuntimeError(f"续跑时 LoRA 权重对不上：{bad[:3]}")
        st = self.torch.load(cur / "trainer_state.pt", map_location="cuda:0", weights_only=False)
        self.opt.load_state_dict(st["opt"])
        print(f"从第 {st['step']} 步续跑（{cur}）", flush=True)
        return int(st["step"])

    # ---- 验证
    def validate(self, step: int, val: list[dict]) -> None:
        from .evaluate import score, summarize

        done = {r["step"] for r in read_jsonl(self.run / "val_summary.jsonl")} if self._has_val() else set()
        if step in done:
            return
        adapter = str(self.ckpt / f"step_{step}") if step else None
        if step:
            self.model.save_pretrained(adapter)
        self.model.eval()
        free_cuda(self.torch)
        t0, recs = time.time(), []
        for i in range(0, len(val), 50):
            trajs = rollout.run(self.pol, self.ret, val[i : i + 50], user_message, n=1, sample=False, **self.rcfg)
            for t in trajs:
                rec = t.record(self.pol.decode)
                rec.update(score(rec))
                recs.append(rec)
        if self.judge is not None:
            v = self.judge.verdicts(
                [{"question": r["question"], "answer": r["golds"], "prediction": r.get("answer") or ""} for r in recs]
            )
            for r, x in zip(recs, v, strict=True):
                r["semantic8"] = x["semantic"]
        write_jsonl(self.run / "val" / f"step_{step}.jsonl", recs)
        s = summarize(recs)
        row = {"step": step, "adapter": adapter, **{k: s[k] for k in ("n", "em", "f1", "answered_rate", "mean_search")}}
        if self.judge is not None:
            row["semantic"] = round(sum(r["semantic8"] for r in recs) / len(recs), 4)
        row.update(status=s["status"], search_hist=s["search_hist"], em_by_source=s["em_by_source"])
        row["seconds"] = round(time.time() - t0, 1)
        with (self.run / "val_summary.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        sem = f"  语义 {row['semantic']:.4f}" if "semantic" in row else ""
        print(f"[val] step {step}: EM {s['em']:.4f}{sem}  作答率 {s['answered_rate']:.3f}  搜索 {s['mean_search']:.2f}")

    def _has_val(self) -> bool:
        return (self.run / "val_summary.jsonl").exists()

    # ---- 一步
    def train_step(self, step: int, items: list[dict]) -> dict:
        from common.grpo import group_advantages

        from .grpo_multi import chunked_logprobs, grpo_loss, pack

        torch, a, model = self.torch, self.a, self.model
        torch.manual_seed(a.seed + step)
        free_cuda(torch)
        torch.cuda.reset_peak_memory_stats()
        model.eval()
        t0 = time.time()
        trajs = rollout.run(
            self.pol, self.ret, items, user_message, n=a.group, sample=True, temperature=a.temperature, **self.rcfg
        )
        t_roll = time.time() - t0
        rewards = self.reward(trajs)
        ems = em_rewards(trajs)
        adv, keep = group_advantages(rewards, a.group)
        idx = [i for i, k in enumerate(keep) if k]
        model.train()
        free_cuda(torch)
        t1, losses, kls, lens, oom_skipped = time.time(), [], [], [], 0

        def micro(mb_i):
            mb = [trajs[i] for i in mb_i]
            ids, att, pos, cmask, K = pack(mb, self.pol.pad)
            ids, att, pos, cmask = ids.cuda(), att.cuda(), pos.cuda(), cmask.cuda()
            with torch.no_grad(), model.disable_adapter():
                ref = chunked_logprobs(model, ids, att, pos, K)
            logp = chunked_logprobs(model, ids, att, pos, K)
            A = torch.tensor([adv[i] for i in mb_i], device=logp.device, dtype=torch.float32)
            loss, kl = grpo_loss(logp, ref, A, cmask, beta=a.beta)
            (loss * len(mb) / len(idx)).backward()
            return float(loss), float(kl), int(ids.shape[1])

        for s in range(0, len(idx), a.micro):
            res = None
            try:
                res = micro(idx[s : s + a.micro])
            except torch.cuda.OutOfMemoryError:
                pass
            if res is None:  # 放不下的那条跳过并记录（种子固定，重跑会在同一处再次 OOM）；在 except 块外释放显存
                oom_skipped += 1
                free_cuda(torch)
                continue
            losses.append(res[0])
            kls.append(res[1])
            lens.append(res[2])
        gnorm = None
        if idx:
            gnorm = float(torch.nn.utils.clip_grad_norm_(self.params, a.clip))
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        n = len(trajs)
        st: dict[str, int] = {}
        for t in trajs:
            st[t.status] = st.get(t.status, 0) + 1
        return {
            "step": step + 1,
            "reward": round(sum(rewards) / n, 4),
            "em": round(sum(ems) / n, 4),
            **(self.judge.last if self.judge is not None else {}),
            "reward_by_source": {
                src: round(sum(r for r, t in zip(rewards, trajs, strict=True) if t.qid.startswith(src)) / (n / 2), 4)
                for src in SOURCES
            },
            "informative_groups": len(idx) // a.group,
            "groups": n // a.group,
            "loss": round(sum(losses) / len(losses), 5) if losses else None,
            "kl": round(sum(kls) / len(kls), 6) if kls else None,
            "grad_norm": round(gnorm, 4) if gnorm is not None else None,
            "mean_search": round(sum(len(t.queries) for t in trajs) / n, 3),
            "mean_model_tokens": round(sum(t.n_model_tokens() for t in trajs) / n, 1),
            "status": st,
            "max_seq_len": max(lens) if lens else None,
            "rollout_s": round(t_roll, 1),
            "train_s": round(time.time() - t1, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "oom_skipped": oom_skipped,
            "gen_batch": self.pol.gen_batch,
        }

    def fit(self, train: list[dict], val: list[dict]) -> None:
        a = self.a
        start = self.load_latest()
        if start % a.eval_every == 0:
            self.validate(start, val)  # 第 0 步 = 不训练的基线；续跑时补上可能没做完的验证
        log = (self.run / "train_log.jsonl").open("a", encoding="utf-8")
        for step in range(start, a.steps):
            items = step_items(train, step)
            if not items:
                raise SystemExit(f"训练顺序只排到第 {step} 步")
            row = self.train_step(step, items)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(
                f"step {row['step']}/{a.steps}  奖励 {row['reward']:.3f}  有信号 {row['informative_groups']}/"
                f"{row['groups']}  搜索 {row['mean_search']:.2f}  KL {row['kl']}  "
                f"{row['rollout_s'] + row['train_s']:.0f}s  {row['peak_mem_gb']}GB",
                flush=True,
            )
            done = step + 1
            if done % a.save_every == 0 or done % a.eval_every == 0 or done == a.steps:
                self.save_latest(done)
            if done % a.eval_every == 0 or done == a.steps:
                self.validate(done, val)
        log.close()


def cmd_train(a) -> None:
    import torch

    plan = Path(a.plan)
    val = list(read_jsonl(plan / "val.jsonl"))[: a.val_limit or None]
    train = list(read_jsonl(plan / "train_order.jsonl"))
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(a.mem_cap_gb, total - 0.5) / total)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k != "fn"}
    cfg.update(lora=LORA, model=MODELS[a.config])
    cfg_path = run / "train_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = {k for k in cfg if k not in ("steps",) and old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"续跑的参数和第一次不同：{sorted(diff)}（换参数请换 --run/--ckpt 目录）")
    write_json(cfg_path, cfg)
    Trainer(a).fit(train, val)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.train_grpo")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--pool", default="data/splits/train_pool.jsonl")
    s.add_argument("--max-steps", type=int, default=1000)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("train")
    s.add_argument("--plan", required=True)
    s.add_argument("--ckpt", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--config", choices=sorted(MODELS), default="8b-nf4")
    s.add_argument("--reward", choices=REWARDS, default="em")
    s.add_argument("--judge-cache", default="runs/judge_cache.sqlite")
    s.add_argument("--steps", type=int, default=500)
    s.add_argument("--group", type=int, default=5)
    s.add_argument("--lr", type=float, default=1e-5)
    s.add_argument("--beta", type=float, default=0.001)
    s.add_argument("--clip", type=float, default=1.0)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--max-search", type=int, default=4)
    s.add_argument("--micro", type=int, default=1)
    s.add_argument("--gen-batch", type=int, default=10)
    s.add_argument("--save-every", type=int, default=10)
    s.add_argument("--eval-every", type=int, default=50)
    s.add_argument("--val-limit", type=int, default=0)
    s.add_argument("--mem-cap-gb", type=float, default=15.0)
    s.add_argument("--seed", type=int, default=20262702)
    s.add_argument("--retriever", default="http://127.0.0.1:8765")
    s.add_argument("--cache", default="runs/retrieval_cache.sqlite")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("select")
    s.add_argument("--run", required=True)
    s.add_argument("--metric", choices=("em", "semantic"), default="em")
    s.set_defaults(fn=cmd_select)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
