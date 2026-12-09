#!/usr/bin/env bash
# R2：bash scripts/run_r2.sh A|B|C|D|E（说明见 docs/R2_运行说明.md；检索服务要先在另一个终端启动）
#   A 测试 + 冒烟（语义奖励，2 步，再续跑到 3 步）
#   B 正式训练 500 步（与 R1 相同的训练顺序、种子、超参数，只换奖励）；中断后重跑 B 即续上
#   C 选 checkpoint（验证集 8B 语义）→ 开发集 500 题评一次
#   D 评判：14B 判 R2；8B 判 R1、R2；规则 Q（R2 对 R1）、规则 S2（R2 对 R0）；抽规则 H 的盲标题
#   E 盲标完成后：规则 H 报告
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
STAGE="${1:?用法：bash scripts/run_r2.sh A|B|C|D|E}"
R=runs/r2; S=data/splits; P=runs/r1/plan
mkdir -p "$R/.done" "$R/judge"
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
SMOKE="--plan $P --ckpt checkpoints/r2_smoke --run runs/r2_smoke --reward semantic --eval-every 2 --save-every 1 --val-limit 10"

case "$STAGE" in
A)
  [[ -f "$P/plan_card.json" ]] || { echo "缺 R1 的训练计划 $P"; exit 1; }
  step tests   python -m pytest -q
  need_server
  step smoke2  python -m sar.train_grpo train $SMOKE --steps 2
  step smoke3  python -m sar.train_grpo train $SMOKE --steps 3
  echo "冒烟完成：看 runs/r2_smoke/train_log.jsonl 和 val_summary.jsonl，然后 bash scripts/run_r2.sh B"
  ;;
B)
  need_server
  echo "$(date '+%F %T') START/RESUME train" | tee -a "$STATUS"
  python -m sar.train_grpo train --plan "$P" --ckpt checkpoints/r2 --run "$R" --reward semantic --steps 500
  touch "$R/.done/train"
  echo "$(date '+%F %T') OK train" | tee -a "$STATUS"
  ;;
C)
  [[ -f "$R/.done/train" ]] || { echo "先跑完 B"; exit 1; }
  need_server
  step select python -m sar.train_grpo select --run "$R" --metric semantic
  AD="$(python -c "import json; print(json.load(open('$R/selected.json'))['adapter'])")"
  step dev    python -m sar.evaluate run --data "$S/dev.jsonl" $M8 --adapter "$AD" --resume --out "$R/dev_selected.jsonl"
  ;;
D)
  [[ -f "$R/.done/dev" ]] || { echo "先跑完 C"; exit 1; }
  J=$R/judge
  step items_r2  python -m sar.compare items --traj "$R/dev_selected.jsonl" --out "$J/items_r2.jsonl"
  step j14_r2    python -m sar.judge score --items "$J/items_r2.jsonl" $M14 --out "$J/judged14_r2.jsonl"
  step j8_r2     python -m sar.judge score --items "$J/items_r2.jsonl" $M8 --out "$J/judged8_r2.jsonl"
  step j8_r1     python -m sar.judge score --items runs/r1/judge/items_selected.jsonl $M8 --out "$J/judged8_r1.jsonl"
  step rule_Q    python -m sar.compare compare --primary semantic \
                   --base runs/r1/dev_selected.jsonl --base-judged runs/r1/judge/judged_selected.jsonl \
                   --new "$R/dev_selected.jsonl" --new-judged "$J/judged14_r2.jsonl" --out "$R/compare_r2_vs_r1.json"
  step rule_S2   python -m sar.compare compare --primary semantic \
                   --base runs/r0/dev_greedy.jsonl --base-judged runs/r1/judge/judged_base.jsonl \
                   --new "$R/dev_selected.jsonl" --new-judged "$J/judged14_r2.jsonl" --out "$R/compare_r2_vs_r0.json"
  step hack_sample python -m sar.hacklabels sample \
                   --sys r1=runs/r1/dev_selected.jsonl:"$J/judged8_r1.jsonl" r2="$R/dev_selected.jsonl":"$J/judged8_r2.jsonl" \
                   --out-dir "$R/hack"
  echo "下一步：盲标 $R/hack/label_sheet.csv（规则同 R0），然后 bash scripts/run_r2.sh E"
  ;;
E)
  python -m sar.labels check --dir "$R/hack"
  step hack_report python -m sar.hacklabels report --dir "$R/hack" --out "$R/hack_report.json"
  ;;
*) echo "未知阶段 $STAGE"; exit 2 ;;
esac
