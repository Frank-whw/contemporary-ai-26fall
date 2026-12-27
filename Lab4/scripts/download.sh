#!/usr/bin/env bash
# Fetch the Multi30k snapshot and the BERTScore model once, on any machine with internet access.
# Behind the GFW: export HF_ENDPOINT=https://hf-mirror.com before running.
# Accepts either the `hf` CLI, the older `huggingface-cli`, or huggingface_hub in Python.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -f "$HERE/../train.py" ]; then CODE_DIR=$(cd "$HERE/.." && pwd); else CODE_DIR=$(cd "$HERE/../code" && pwd); fi
LAB4_ROOT=${LAB4_ROOT:-$(dirname "$CODE_DIR")}
LAB4_DATA=${LAB4_DATA:-$LAB4_ROOT/data}
export HF_HOME=${HF_HOME:-$LAB4_ROOT/hf_home}
PY=${PY:-python}

if command -v hf >/dev/null 2>&1; then
  hf download bentrevett/multi30k --repo-type dataset --local-dir "$LAB4_DATA/multi30k" --max-workers 8
  hf download microsoft/deberta-large-mnli --max-workers 16 \
    --exclude "*.h5" --exclude "*.msgpack" --exclude "*.ot" --exclude "tf_*" --exclude "flax_*" --exclude "rust_*"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download bentrevett/multi30k --repo-type dataset --local-dir "$LAB4_DATA/multi30k" --max-workers 8
  huggingface-cli download microsoft/deberta-large-mnli --max-workers 16 \
    --exclude "*.h5" --exclude "*.msgpack" --exclude "*.ot" --exclude "tf_*" --exclude "flax_*" --exclude "rust_*"
else
  "$PY" - "$LAB4_DATA" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

data = Path(sys.argv[1])
snapshot_download("bentrevett/multi30k", repo_type="dataset", local_dir=str(data / "multi30k"), max_workers=8)
snapshot_download(
    "microsoft/deberta-large-mnli", max_workers=16,
    ignore_patterns=["*.h5", "*.msgpack", "*.ot", "tf_*", "flax_*", "rust_*"],
)
PY
fi
echo "data -> $LAB4_DATA/multi30k ; HF_HOME -> $HF_HOME"
