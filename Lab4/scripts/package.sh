#!/usr/bin/env bash
# Build the submission archive: code/ + report.pdf + README.md + requirements.txt only.
set -euo pipefail
LAB4=$(cd "$(dirname "$0")/.." && pwd)
NAME="10245501488_王宏伟_Seq2Seq"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/code/scripts"
rsync -a --exclude "__pycache__" --exclude "*.pyc" "$LAB4/code/" "$STAGE/code/"
cp "$LAB4/scripts/run_h200.sh" "$LAB4/scripts/download.sh" "$STAGE/code/scripts/"
cp "$LAB4/report/report.pdf" "$LAB4/README.md" "$LAB4/requirements.txt" "$STAGE/"

rm -f "$LAB4/$NAME.zip"
(cd "$STAGE" && zip -qr -X "$LAB4/$NAME.zip" code report.pdf README.md requirements.txt)
echo "$LAB4/$NAME.zip"
