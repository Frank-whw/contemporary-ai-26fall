#!/usr/bin/env bash
# Full Lab 4 pipeline on one GPU: tests -> 3-seed main runs -> ablations -> test-set evaluation -> summary.
# Every run is sequential on the same device so that epoch times / throughput are comparable.
# Re-running the script skips finished runs and evaluations.
#
# Inputs (override with env vars; the GPU node needs no internet access):
#   $LAB4_DATA/multi30k/*.jsonl  local snapshot of bentrevett/multi30k  (default: <parent of code>/data)
#   $HF_HOME                     HF cache containing microsoft/deberta-large-mnli
#   $LAB4_OUTPUTS                results                                  (default: <parent of code>/outputs)
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# repository layout: Lab4/scripts + Lab4/code; submission layout: code/scripts inside code/
if [ -f "$HERE/../train.py" ]; then CODE_DIR=$(cd "$HERE/.." && pwd); else CODE_DIR=$(cd "$HERE/../code" && pwd); fi
LAB4_ROOT=${LAB4_ROOT:-$(dirname "$CODE_DIR")}
PY=${PY:-python}
export LAB4_DATA=${LAB4_DATA:-$LAB4_ROOT/data} LAB4_OUTPUTS=${LAB4_OUTPUTS:-$LAB4_ROOT/outputs}
export HF_HOME=${HF_HOME:-$LAB4_ROOT/hf_home}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -d /usr/local/nvidia ]; then
  export PATH=/usr/local/nvidia/bin:$PATH LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}
fi

cd "$CODE_DIR"
LOG=$LAB4_OUTPUTS/logs
mkdir -p "$LOG"

"$PY" - > "$LAB4_OUTPUTS/env.json" <<'PY'
import json, platform, shutil, subprocess, torch, transformers, bert_score, sacrebleu, tokenizers
query = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
smi = subprocess.run(query, capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else None
print(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": smi,
                  "transformers": transformers.__version__, "bert_score": bert_score.__version__,
                  "sacrebleu": sacrebleu.__version__, "tokenizers": tokenizers.__version__,
                  "precision": "fp32 (TF32 disabled)"}, indent=2))
PY
cat "$LAB4_OUTPUTS/env.json"

"$PY" tests/test_all.py 2>&1 | tee "$LOG/tests.log"
"$PY" data.py > "$LOG/data.log" 2>&1

train() {  # train <run-name> <args...>
  local name=$1; shift
  echo "[$(date '+%F %T')] train $name"
  "$PY" train.py "$@" > "$LOG/train_$name.log" 2>&1
  tail -n 1 "$LOG/train_$name.log"
}

MODELS="rnn_vanilla rnn_attn trans_postln trans_modern"
for seed in 42 43 44; do
  for m in $MODELS; do train "${m}_s$seed" --model "$m" --seed "$seed"; done
done

for m in trans_postln trans_modern; do
  train "${m}_s42_nowarm"        --model $m --warmup 0 --tag nowarm
  train "${m}_s42_nowarm_lr1e-3" --model $m --warmup 0 --lr 1e-3 --tag nowarm_lr1e-3
  train "${m}_s42_lr1e-3"        --model $m --lr 1e-3 --tag lr1e-3
done
train trans_modern_s42_ls0 --model trans_modern --label-smoothing 0 --tag ls0
train rnn_vanilla_s42_ss   --model rnn_vanilla --tf-min 0.5 --tag ss
train rnn_attn_s42_ss      --model rnn_attn --tf-min 0.5 --tag ss

# stress test of the warmup dependence: no gradient clipping, lr 1e-3, 3+3 and 6+6 layers
for m in trans_postln trans_modern; do
  train "${m}_s42_noclip_nowarm_lr1e-3"      --model $m --clip inf --warmup 0 --lr 1e-3 --tag noclip_nowarm_lr1e-3
  train "${m}_s42_deep_noclip_lr1e-3"        --model $m --layers 6 --clip inf --lr 1e-3 --tag deep_noclip_lr1e-3
  train "${m}_s42_deep_noclip_nowarm_lr1e-3" --model $m --layers 6 --clip inf --warmup 0 --lr 1e-3 \
    --tag deep_noclip_nowarm_lr1e-3
done

echo "[$(date '+%F %T')] bench_length"
[ -f "$LAB4_OUTPUTS/bench_length.json" ] || "$PY" bench_length.py > "$LOG/bench_length.log" 2>&1

echo "[$(date '+%F %T')] evaluate"
MAIN42=$(for m in $MODELS; do printf "%s_s42 " "$m"; done)
OTHERS=$(cd "$LAB4_OUTPUTS/runs" && ls -d */ | tr -d / | grep -vxF -f <(tr ' ' '\n' <<< "$MAIN42" | sed '/^$/d'))
"$PY" evaluate.py --grid --attn --runs $MAIN42 > "$LOG/eval_main42.log" 2>&1
"$PY" evaluate.py --runs $OTHERS > "$LOG/eval_others.log" 2>&1
"$PY" evaluate.py --summarize | tee "$LOG/summary.log"
echo "[$(date '+%F %T')] done"
