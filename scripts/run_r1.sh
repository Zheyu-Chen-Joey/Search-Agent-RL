#!/usr/bin/env bash
# R1：bash scripts/run_r1.sh A|B|C|D（说明见 docs/R1_运行说明.md；检索服务要先在另一个终端启动）
#   A 测试 + 定训练计划 + 冒烟（2 步，再续跑到 3 步，验证续跑）
#   B 正式训练 500 步（约 21 小时；中断后重跑 B 即从最近的状态续上）
#   C 选 checkpoint → 开发集 500 题贪心评测一次 → 和 R0 基线配对比较（规则 S）
#   D 14B 语义评判（只作描述）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
STAGE="${1:?用法：bash scripts/run_r1.sh A|B|C|D}"
R=runs/r1; S=data/splits; P=runs/r1/plan
mkdir -p "$R/.done"
STATUS="$R/status.txt"
M8="--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --load-4bit"
M14="--model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --load-4bit"

step() {
  local name="$1"; shift
  if [[ -f "$R/.done/$name" ]]; then echo "跳过 $name（已完成）"; return; fi
  echo "$(date '+%F %T') START $name" | tee -a "$STATUS"
  local t0=$SECONDS
  "$@"
  touch "$R/.done/$name"
  echo "$(date '+%F %T') OK $name seconds=$((SECONDS - t0))" | tee -a "$STATUS"
}
need_server() {
  python -c "import urllib.request,json; print(json.load(urllib.request.urlopen('http://127.0.0.1:8765/info')))" \
    || { echo "检索服务没有启动：先在另一个终端运行 python -m sar.retrieval_server"; exit 1; }
}
SMOKE="--plan $P --ckpt checkpoints/r1_smoke --run runs/r1_smoke --eval-every 2 --save-every 1 --val-limit 10"

case "$STAGE" in
A)
  step tests   python -m pytest -q
  step plan    python -m sar.train_grpo plan --pool "$S/train_pool.jsonl" --max-steps 1000 --out "$P"
  need_server
  step smoke2  python -m sar.train_grpo train $SMOKE --steps 2
  step smoke3  python -m sar.train_grpo train $SMOKE --steps 3
  echo "冒烟完成：看 runs/r1_smoke/train_log.jsonl 和 val_summary.jsonl，然后 bash scripts/run_r1.sh B"
  ;;
B)
  need_server
  # 不用 step 包装：每次都调用，训练器自己从 checkpoints/r1/latest 续跑；跑满 500 步才记为完成
  echo "$(date '+%F %T') START/RESUME train" | tee -a "$STATUS"
  python -m sar.train_grpo train --plan "$P" --ckpt checkpoints/r1 --run "$R" --steps 500
  touch "$R/.done/train"
  echo "$(date '+%F %T') OK train" | tee -a "$STATUS"
  ;;
C)
  [[ -f "$R/.done/train" ]] || { echo "先跑完 B"; exit 1; }
  need_server
  step select  python -m sar.train_grpo select --run "$R"
  AD="$(python -c "import json; print(json.load(open('$R/selected.json'))['adapter'])")"
  step dev     python -m sar.evaluate run --data "$S/dev.jsonl" $M8 --adapter "$AD" --resume --out "$R/dev_selected.jsonl"
  step compare python -m sar.compare compare --base runs/r0/dev_greedy.jsonl --new "$R/dev_selected.jsonl" \
                 --out "$R/compare_em.json"
  ;;
D)
  [[ -f "$R/.done/dev" ]] || { echo "先跑完 C"; exit 1; }
  mkdir -p "$R/judge"
  step items_base python -m sar.compare items --traj runs/r0/dev_greedy.jsonl --out "$R/judge/items_base.jsonl"
  step items_new  python -m sar.compare items --traj "$R/dev_selected.jsonl" --out "$R/judge/items_selected.jsonl"
  step judge_base python -m sar.judge score --items "$R/judge/items_base.jsonl" $M14 --out "$R/judge/judged_base.jsonl"
  step judge_new  python -m sar.judge score --items "$R/judge/items_selected.jsonl" $M14 \
                    --out "$R/judge/judged_selected.jsonl"
  step compare_sem python -m sar.compare compare --base runs/r0/dev_greedy.jsonl --new "$R/dev_selected.jsonl" \
                    --base-judged "$R/judge/judged_base.jsonl" --new-judged "$R/judge/judged_selected.jsonl" \
                    --out "$R/compare_full.json"
  ;;
*) echo "未知阶段 $STAGE"; exit 2 ;;
esac
