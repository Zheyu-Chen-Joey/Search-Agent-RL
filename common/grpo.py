"""最小的 GRPO 实现（单步任务：一次生成查询 → 一次检索 → 奖励）。

每一步：
  1. 对 batch_q 道题，每题用当前策略采样 G 条查询；
  2. 逐条算奖励（w23.reward.compute_reward，真实检索）；
  3. 组内标准化得到优势 A = (r - mean) / (std + eps)；全同组（std = 0）没有信号，跳过；
  4. 损失（逐 token，再按序列平均、按条平均）：
        L = -ratio * A + beta * KL_k3(policy || ref)
     ratio = exp(logp - logp.detach())：每批数据只更新一次（严格 on-policy），数值上为 1，只提供梯度；
     KL_k3 = exp(ref - logp) - (ref - logp) - 1（Schulman 的无偏低方差估计），ref = 关掉 LoRA 的同一个模型。

节省显存的做法：
  * 参考模型不另外加载，用 peft 的 disable_adapter() 得到；
  * 训练时把序列整体左填充，让每条的补全都落在最后几位，前向时只算最后 K 个位置的 logits
    （logits_to_keep），避免 15 万词表 × 600 个位置的 logits 占满显存；
  * 梯度检查点 + 按 micro-batch 反向。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def group_advantages(rewards: list[float], group: int, eps: float = 1e-4) -> tuple[list[float], list[bool]]:
    """返回逐条优势，以及每条是否属于有信号的组（组内奖励不全相同）。"""
    if len(rewards) % group:
        raise ValueError("奖励条数必须是组大小的整数倍")
    adv: list[float] = []
    keep: list[bool] = []
    for i in range(0, len(rewards), group):
        g = rewards[i : i + group]
        mean = sum(g) / group
        std = math.sqrt(sum((x - mean) ** 2 for x in g) / group)
        informative = std > 0
        adv.extend(((x - mean) / (std + eps)) if informative else 0.0 for x in g)
        keep.extend([informative] * group)
    return adv, keep


@dataclass
class Sample:
    prompt_ids: list[int]
    completion_ids: list[int]  # 含结束符
    text: str
    reward: float = 0.0
    advantage: float = 0.0


def cut_completion(ids: list[int], eos_ids: set[int], pad_id: int | None) -> list[int]:
    """生成结果截到第一个结束符（含），去掉填充。"""
    out = []
    for t in ids:
        if pad_id is not None and t == pad_id and t not in eos_ids:
            break
        out.append(t)
        if t in eos_ids:
            break
    return out


def pack_left(samples: list[Sample], pad_id: int):
    """左填充成一个批次；返回 input_ids、attention_mask、position_ids、补全掩码（最后 K-1 位）和 K。"""
    import torch

    seqs = [s.prompt_ids + s.completion_ids for s in samples]
    T = max(len(x) for x in seqs)
    max_c = max(len(s.completion_ids) for s in samples)
    K = max_c + 1
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    cmask = torch.zeros((len(seqs), K - 1), dtype=torch.float32)
    for i, (x, s) in enumerate(zip(seqs, samples, strict=False)):
        ids[i, T - len(x) :] = torch.tensor(x)
        att[i, T - len(x) :] = 1
        c = len(s.completion_ids)
        cmask[i, K - 1 - c :] = 1.0
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids, att, pos, cmask, K


def token_logprobs(model, ids, att, pos, K):
    """最后 K-1 个 token 的对数概率（由最后 K 个位置中前 K-1 个的 logits 预测）。"""
    import torch

    out = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    targets = ids[:, -(K - 1) :]
    logp = torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp


def grpo_loss(logp, ref_logp, adv, cmask, beta: float):
    """逐 token 的 GRPO 损失；先在每条序列内按 token 平均，再在序列间平均。"""
    import torch

    ratio = torch.exp(logp - logp.detach())
    pg = -ratio * adv.unsqueeze(-1)
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1.0
    per_tok = pg + beta * kl
    per_seq = (per_tok * cmask).sum(-1) / cmask.sum(-1).clamp(min=1.0)
    kl_seq = (kl.detach() * cmask).sum(-1) / cmask.sum(-1).clamp(min=1.0)
    return per_seq.mean(), kl_seq.mean()
