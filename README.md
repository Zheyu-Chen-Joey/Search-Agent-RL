# Search-Agent-RL

**用轨迹级强化学习训练一个多轮检索 Agent：模型自己决定搜几次、搜什么、何时作答，整条轨迹用 GRPO 优化；单卡 RTX 4080 SUPER 16 GB。**
协议沿用 [Search-R1](https://arxiv.org/abs/2503.09516)，在 7 个公开问答集（NQ、TriviaQA、PopQA、HotpotQA、2Wiki、MuSiQue、Bamboogle）上报告 EM；
另一个问题：奖励用 EM 还是用经人工验证的语义评判，哪个学到的真本事更多。

> 状态：**R0–R3 全部完成**。7 个公开测试集（3,125 题）上，多轮 GRPO 让 EM 从 0.307 提升到 0.339（EM 奖励）/ 0.341（语义奖励），均显著；域外 5 个集合 +2.8（显著）；语义奖励比 EM 奖励的语义正确率高 1.9 个点（显著）。每一轮的判定规则在运行前写进 `docs/`，运行后不改。

| 轮次 | 内容 | 状态 |
| --- | --- | --- |
| R0 | 检索服务、数据划分、4B / 8B 实测选型、不训练的基线、语义评判在 NQ 上补验 | ✅ 选 8B NF4；基线 dev EM 0.322；两个评判都通过（[结果](docs/R0_结果.md)） |
| R1 | GRPO，奖励 = EM | ✅ dev EM 0.322 → 0.388（区间 [+3.4, +9.8]），HotpotQA +10.0，语义正确率 +6.0；不搜就答 121 → 18 题（[结果](docs/R1_结果.md)） |
| R2 | GRPO，奖励 = 语义评判（其余与 R1 相同）；人工盲检有没有钻评判的空子 | ✅ 14B 语义 0.546（R1 0.518，差 +2.8 不显著；对基线 +8.8 显著）；盲检精确率 0.75（R1 0.80）（[结果](docs/R2_结果.md)） |
| R3 | 7 个公开测试集，只评测一次 | ✅ 平均 EM 0.305 → 0.339 / 0.340；T1–T4 全部满足，包括域外泛化 +2.8（[结果](docs/R3_结果.md)） |

```mermaid
flowchart LR
    Q[问题] --> G[策略 LLM<br/>Qwen3 + LoRA]
    G -- "&lt;search&gt; 查询" --> R[BM25 检索服务<br/>wiki-18, top-3]
    R -- "&lt;information&gt; 结果（训练时遮蔽）" --> G
    G -- "&lt;answer&gt;" --> A[答案]
    A --> W[奖励：EM 或 语义评判]
    W -. GRPO 更新 .-> G
```

## 仓库结构

```
sar/
  prompt.py            Search-R1 模板与检索结果格式
  rollout.py           多轮采样循环（模型段 / 检索段分开记录）
  hf_policy.py         transformers 策略：批量生成、停止串、LoRA
  grpo_multi.py        多轮 GRPO：检索段遮蔽、长序列分块算 log 概率
  retrieval_server.py  BM25 检索服务（独立的 pyserini 环境）
  retriever.py         检索客户端（sqlite 缓存）与测试用假检索器
  data.py              FlashRAG 数据下载与一次性划分
  evaluate.py          跑轨迹、汇总、BM25 描述
  bench.py             训练步实测与选型规则
  train_grpo.py        多轮 GRPO 训练：固定训练顺序、续跑、验证集选 checkpoint
  compare.py           两份轨迹的配对比较（bootstrap + 符号检验）
  hacklabels.py        R2：奖励是否被钻空子的盲标抽样与报告
  r3.py                R3：测试集哈希核对、合并与最终报告
  judge.py、labels.py  语义评判与人工盲标（来自 Multihop-Agent-RL，W24 验证过）
common/                从 Multihop-Agent-RL 复制：GRPO 核心、配对 bootstrap、读写
scripts/run_r*.sh     每一轮的流水线
docs/                  每一轮的运行说明（事先登记）与结果
```

## 快速开始

```bash
pip install -r requirements.txt && python -m pytest -q      # 测试不需要 GPU
```
完整步骤见 [docs/R0_运行说明.md](docs/R0_运行说明.md)。

## 来源

通用代码（`common/`、`sar/judge.py`、`sar/labels.py`）来自作者的 [Multihop-Agent-RL](https://github.com/Zheyu-Chen-Joey/Multihop-Agent-RL)。
数据来自 [FlashRAG_datasets](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)（CC BY-SA 4.0）；检索索引来自 pyserini 的 `wikipedia-dpr-100w`。
