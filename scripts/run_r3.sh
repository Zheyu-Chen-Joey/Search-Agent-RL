#!/usr/bin/env bash
# R3：bash scripts/run_r3.sh A|B|C（说明见 docs/R3_运行说明.md；检索服务要先在另一个终端启动）
#   A 测试 + 核对 7 个测试集的哈希并合并（3,125 题）
#   B 三个模型各评一次：R0 底座、R1 第 300 步、R2 第 300 步（约 10–15 小时；中断后重跑 B 即续上）
#   C 14B 语义评判 + 报告（规则 T1–T4）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
STAGE="${1:?用法：bash scripts/run_r3.sh A|B|C}"
R=runs/r3; T=runs/r3/test_all.jsonl
mkdir -p "$R/.done" "$R/judge"
STATUS="$R/status.txt"
M8="--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --load-4bit"
M14="--model Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --load-4bit"
EV="--chunk 32 --gen-batch 12 --resume"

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

case "$STAGE" in
A)
  step tests python -m pytest -q
  step build python -m sar.r3 build --splits data/splits --out "$T"
  ;;
B)
  [[ -f "$R/.done/build" ]] || { echo "先跑 A"; exit 1; }
  need_server
  step eval_r0 python -m sar.evaluate run --data "$T" $M8 $EV --out "$R/r0.jsonl"
  step eval_r1 python -m sar.evaluate run --data "$T" $M8 --adapter checkpoints/r1/step_300 $EV --out "$R/r1.jsonl"
  step eval_r2 python -m sar.evaluate run --data "$T" $M8 --adapter checkpoints/r2/step_300 $EV --out "$R/r2.jsonl"
  ;;
C)
  [[ -f "$R/.done/eval_r2" ]] || { echo "先跑完 B"; exit 1; }
  for s in r0 r1 r2; do
    step "items_$s" python -m sar.compare items --traj "$R/$s.jsonl" --out "$R/judge/items_$s.jsonl"
    step "j14_$s"   python -m sar.judge score --items "$R/judge/items_$s.jsonl" $M14 --out "$R/judge/j14_$s.jsonl"
  done
  step report python -m sar.r3 report --test "$T" --out "$R/report.json" --sys \
    r0="$R/r0.jsonl":"$R/judge/j14_r0.jsonl" r1="$R/r1.jsonl":"$R/judge/j14_r1.jsonl" r2="$R/r2.jsonl":"$R/judge/j14_r2.jsonl"
  ;;
*) echo "未知阶段 $STAGE"; exit 2 ;;
esac
