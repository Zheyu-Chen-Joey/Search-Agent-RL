"""R0：测一个训练步（8 题 × 每题 5 条轨迹的采样 + 一次 GRPO 反向）的耗时与显存，按事先写定的规则选模型。

    python -m sar.bench run --config 8b-nf4 --out runs/r0/bench_8b-nf4.json
    python -m sar.bench run --config 4b-bf16 --out runs/r0/bench_4b-bf16.json
    python -m sar.bench choose --results runs/r0/bench_*.json --out runs/r0/model_choice.json

规则（docs/R0_运行说明.md）：一步 ≤ 4 分钟且显存峰值 ≤ 15 GB 的配置里优先 8B；都不满足选最快的。
为了让“有梯度的组”一定存在，训练部分即使全组同分也照常做一次前向与反向（只为测时间与显存）。
"""

from __future__ import annotations

import argparse
import glob
import json
import time

from common.jsonio import read_jsonl, write_json

from . import rollout
from .metrics import exact_match
from .prompt import user_message

CONFIGS = {
    "8b-nf4": {"model": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218", "load_4bit": True},
    "4b-bf16": {"model": "Qwen/Qwen3-4B", "revision": None, "load_4bit": False},
}
LORA = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.0,
    "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
MAX_STEP_MIN, MAX_MEM_GB = 4.0, 15.0


def cmd_run(a) -> None:
    import torch

    from common.grpo import group_advantages

    from .grpo_multi import chunked_logprobs, grpo_loss, pack
    from .hf_policy import HFPolicy
    from .retriever import HTTPRetriever

    cfg = CONFIGS[a.config]
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    # 把 PyTorch 能用的显存限制在门槛（15 GB）以内：超出就是 OOM（按规则 M 记为不满足），
    # 不让它溢出到 Windows 共享内存（WSL 下会极慢并报 "CUDA driver error: device not ready"）。
    cap = min(MAX_MEM_GB, total_gb - 0.5)
    torch.cuda.set_per_process_memory_fraction(cap / total_gb)
    pol = HFPolicy(cfg["model"], cfg["revision"], cfg["load_4bit"], lora=LORA, gen_batch=a.gen_batch)
    ret = HTTPRetriever(a.retriever, cache=a.cache)
    items = list(read_jsonl(a.data))[: a.questions]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trajs = rollout.run(pol, ret, items, user_message, n=a.group, sample=True, temperature=1.0)
    t_roll = time.time() - t0
    rewards = [float(exact_match(t.answer, t.golds)) for t in trajs]
    adv, keep = group_advantages(rewards, a.group)

    model = pol.model
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    t1 = time.time()
    lens = []
    for i in range(0, len(trajs), a.micro):
        mb = trajs[i : i + a.micro]
        ids, att, pos, cmask, K = pack(mb, pol.pad)
        ids, att, pos, cmask = ids.cuda(), att.cuda(), pos.cuda(), cmask.cuda()
        lens.append(int(ids.shape[1]))
        with torch.no_grad(), model.disable_adapter():
            ref = chunked_logprobs(model, ids, att, pos, K)
        logp = chunked_logprobs(model, ids, att, pos, K)
        A = torch.tensor(adv[i : i + a.micro], device=logp.device, dtype=torch.float32)
        loss, _ = grpo_loss(logp, ref, A, cmask, beta=0.001)
        (loss * len(mb) / len(trajs)).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t_train = time.time() - t1
    res = {
        "config": a.config,
        **cfg,
        "questions": len(items),
        "group": a.group,
        "micro": a.micro,
        "gen_batch": a.gen_batch,
        "rollout_s": round(t_roll, 1),
        "train_s": round(t_train, 1),
        "step_min": round((t_roll + t_train) / 60, 2),
        "peak_mem_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "em_mean": round(sum(rewards) / len(rewards), 3),
        "informative": sum(keep) // a.group,
        "mean_search": round(sum(len(t.queries) for t in trajs) / len(trajs), 2),
        "mean_model_tokens": round(sum(t.n_model_tokens() for t in trajs) / len(trajs), 1),
        "max_seq_len": max(lens),
        "status": {s: sum(t.status == s for t in trajs) for s in {t.status for t in trajs}},
    }
    res["mem_cap_gb"] = round(cap, 2)
    res["gen_oom_splits"] = getattr(pol, "oom_splits", 0)
    res["final_gen_batch"] = pol.gen_batch
    write_json(a.out, res)
    print(json.dumps(res, ensure_ascii=False))


def cmd_run_safe(a) -> None:
    """训练部分 OOM（超过 15 GB 上限）时也写出结果：记为不满足规则 M，而不是让 B 阶段整体失败。"""
    import torch

    try:
        cmd_run(a)
    except torch.cuda.OutOfMemoryError as e:
        res = {
            "config": a.config,
            **CONFIGS[a.config],
            "oom": True,
            "error": str(e)[:300],
            "rollout_s": None,
            "train_s": None,
            "step_min": 1e9,
            "peak_mem_gb": 999.0,
            "em_mean": None,
        }
        write_json(a.out, res)
        print(json.dumps(res, ensure_ascii=False))


def cmd_choose(a) -> None:
    rs = [json.load(open(p, encoding="utf-8")) for pat in a.results for p in glob.glob(pat)]
    ok = [r for r in rs if r["step_min"] <= MAX_STEP_MIN and r["peak_mem_gb"] <= MAX_MEM_GB]
    if ok:
        pick = next((r for r in ok if r["config"] == "8b-nf4"), min(ok, key=lambda r: r["step_min"]))
        why = "满足两条门槛；8B 优先" if pick["config"] == "8b-nf4" else "满足门槛的只有它"
    else:
        pick = min(rs, key=lambda r: r["step_min"])
        why = "都不满足门槛：选最快的，训练步数按 R1 ≤ 24 小时倒推"
    steps_24h = int(24 * 60 / pick["step_min"])
    res = {
        "choice": pick["config"],
        "why": why,
        "steps_in_24h": steps_24h,
        "rule": {"max_step_min": MAX_STEP_MIN, "max_mem_gb": MAX_MEM_GB},
        "candidates": [
            {k: r[k] for k in ("config", "step_min", "peak_mem_gb", "rollout_s", "train_s", "em_mean")} for r in rs
        ],
    }
    write_json(a.out, res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sar.bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--config", choices=sorted(CONFIGS), required=True)
    s.add_argument("--data", default="data/splits/dev.jsonl")
    s.add_argument("--questions", type=int, default=8)
    s.add_argument("--group", type=int, default=5)
    s.add_argument("--micro", type=int, default=1)
    s.add_argument("--gen-batch", type=int, default=10)
    s.add_argument("--retriever", default="http://127.0.0.1:8765")
    s.add_argument("--cache", default="runs/retrieval_cache.sqlite")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_run_safe)
    s = sub.add_parser("choose")
    s.add_argument("--results", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_choose)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
