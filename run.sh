#!/usr/bin/env bash
# Gera submissions/submission.csv. Uso (Linux): bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.12
    uv pip install --python "$PY" -r requirements.txt
  else
    python3.12 -m venv .venv
    "$PY" -m pip install -r requirements.txt
  fi
fi

for f in "data/raw/kaggle-training set/kaggle-training set/train_spectra.csv" \
         "data/raw/kaggle-test/kaggle-test/test_spectra.csv"; do
  [ -f "$f" ] || { echo "ERRO: falta $f (extraia o zip da competição em data/raw/)" >&2; exit 1; }
done

"$PY" src/train.py
