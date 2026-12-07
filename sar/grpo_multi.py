"""多轮轨迹的 GRPO：在 common/grpo.py 的基础上处理“模型段 / 检索段交错”的损失遮蔽与长序列。

* 补全 = 提示词之后的全部 token；损失掩码只在模型生成的段上为 1，<information> 检索段为 0（Search-R1 的做法）；
* 序列整体左填充，补全落在最后 K-1 位；
* 长补全（上千 token）× 15 万词表的 logits 放不下：先取最后 K 个位置的隐状态，
  再按块算 lm_head + log_softmax，每块用 checkpoint 包起来（反向时重算，不保留整块 logits）。
"""

from __future__ import annotations

from common.grpo import grpo_loss  # noqa: F401  （训练脚本从这里导入）


def pack(trajs, pad_id: int):
    """trajs: rollout.Traj 列表。返回 ids、att、pos、cmask（最后 K-1 位）、K。"""
    import torch

    seqs, masks = [], []
    for t in trajs:
        comp, m = [], []
        for ids, is_model in t.segs:
            comp += ids
            m += [1.0 if is_model else 0.0] * len(ids)
        seqs.append(t.prompt_ids + comp)
        masks.append(m)
    T = max(len(s) for s in seqs)
    K = max(len(m) for m in masks) + 1
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    cmask = torch.zeros((len(seqs), K - 1), dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, masks, strict=True)):
        ids[i, T - len(s) :] = torch.tensor(s)
        att[i, T - len(s) :] = 1
        if m:
            cmask[i, K - 1 - len(m) :] = torch.tensor(m)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return ids, att, pos, cmask, K


def _parts(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def chunked_logprobs(model, ids, att, pos, K: int, chunk: int = 256):
    """最后 K-1 个 token 的对数概率；按块计算 logits，反向时逐块重算。"""
    import torch
    from torch.utils.checkpoint import checkpoint

    backbone, head = _parts(model)
    h = backbone(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).last_hidden_state
    h = h[:, -K:-1, :]
    targets = ids[:, -(K - 1) :]

    def piece(hc, tc):
        logits = head(hc).float()
        return torch.log_softmax(logits, dim=-1).gather(-1, tc.unsqueeze(-1)).squeeze(-1)

    outs = []
    for s in range(0, K - 1, chunk):
        hc, tc = h[:, s : s + chunk], targets[:, s : s + chunk]
        outs.append(checkpoint(piece, hc, tc, use_reentrant=False) if torch.is_grad_enabled() else piece(hc, tc))
    return torch.cat(outs, dim=1)
