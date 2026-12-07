#!/usr/bin/env bash
# R0：bash scripts/run_r0.sh A|B|C|D（说明见 docs/R0_运行说明.md；检索服务要先在另一个终端启动）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
STAGE="${1:?用法：bash scripts/run_r0.sh A|B|C|D}"
R=runs/r0; S=data/splits
mkdir -p "$R/.done"
STATUS="$R/status.txt"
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
    || { echo "检索服务没有启动：先在另一个终端运行 python -m sar.retrieval_server（见运行说明第 4 节）"; exit 1; }
}
choice() { python -c "import json; print(json.load(open('$R/model_choice.json'))['choice'])"; }
model_args() {
  case "$(choice)" in
    8b-nf4)  echo "--model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --load-4bit" ;;
    4b-bf16) echo "--model Qwen/Qwen3-4B" ;;
  esac
}

case "$STAGE" in
A)
  step tests     python -m pytest -q
  step download  python -m sar.data download --out data/raw
  step split     python -m sar.data split --raw data/raw --out "$S"
  need_server
  step recall    python -m sar.evaluate recall --data "$S/dev.jsonl" --out "$R/bm25_recall.json"
  ;;
B)
  need_server
  step bench_8b  python -m sar.bench run --config 8b-nf4 --out "$R/bench_8b-nf4.json"
  step bench_4b  python -m sar.bench run --config 4b-bf16 --out "$R/bench_4b-bf16.json"
  step choose    python -m sar.bench choose --results "$R/bench_*.json" --out "$R/model_choice.json"
  ;;
C)
  need_server
  MA="$(model_args)"
  step greedy    python -m sar.evaluate run --data "$S/dev.jsonl" $MA --resume --out "$R/dev_greedy.jsonl"
  step sample5   python -m sar.evaluate run --data "$S/dev.jsonl" $MA --n 5 --temperature 1.0 --limit 100 \
                   --resume --out "$R/dev_s5.jsonl"
  step labels    python -m sar.labels sample --traj "$R/dev_greedy.jsonl" --out-dir "$R/labels"
  echo "下一步：标注 $R/labels/label_sheet.csv，然后 bash scripts/run_r0.sh D"
  ;;
D)
  python -m sar.labels check --dir "$R/labels"
  MA="$(model_args)"
  step judge_base python -m sar.judge score --items "$R/labels/items.jsonl" $MA --out "$R/labels/judge_base.jsonl"
  step judge_14b  python -m sar.judge score --items "$R/labels/items.jsonl" $M14 --out "$R/labels/judge14.jsonl"
  python -m sar.labels report --dir "$R/labels" --judged base="$R/labels/judge_base.jsonl" 14b="$R/labels/judge14.jsonl" \
    --out "$R/judge_nq.json"
  ;;
*) echo "未知阶段 $STAGE"; exit 2 ;;
esac
