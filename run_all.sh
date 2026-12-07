#!/usr/bin/env bash
# Reproduz o projeto inteiro em Linux (Fedora/Ubuntu). Ver README.md.
# Uso: bash run_all.sh            (pipeline completo, ~40–60 min em CPU de 8+ núcleos)
#      bash run_all.sh --quick    (só treina os modelos finais e gera as submissões)
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  echo ">> Criando ambiente virtual (.venv) com Python 3.12"
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.12
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    python3.12 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
  fi
fi

TRAIN="data/raw/kaggle-training set/kaggle-training set/train_spectra.csv"
TEST="data/raw/kaggle-test/kaggle-test/test_spectra.csv"
if [ ! -f "$TRAIN" ] || [ ! -f "$TEST" ]; then
  echo "ERRO: dados da competição ausentes. Extraia o zip do Kaggle em data/raw/ (ver README)." >&2
  exit 1
fi
mkdir -p outputs submissions

if [ "${1:-}" != "--quick" ]; then
  echo ">> 1/7 EDA";                       $PY -I src/eda.py;        $PY -I src/eda_noise.py
  echo ">> 2/7 Benchmark (11 modelos x 4 pré-processamentos)"
  $PY -I src/benchmark.py --tag main
  echo ">> 3/7 Robustez / transplante de ruído"
  $PY -I src/robust.py --models plsda,svm_lin,logreg,svm_rbf,lgbm,xgb --preps full_b4,bio_sg_b2 --aug none --tag none
  $PY -I src/robust.py --models plsda,svm_lin,logreg,svm_rbf,lgbm,xgb --preps full_b4,bio_sg_b2 --aug tp --tag tp
  echo ">> 4/7 CNN 1D (~16 min cada em CPU)"
  $PY -I src/cnn.py --prep full_sg_b4
  $PY -I src/cnn.py --prep full_sg_b4 --transplant
  echo ">> 5/7 TabPFN v2";                  $PY -I src/benchmark.py --models tabpfn --preps full_b4,bio_sg_b2 --jobs 4 --tag tabpfn
  echo ">> 6/7 Resumo + seleção do ensemble"
  $PY -I src/summarize.py;                $PY -I src/ensemble.py
  echo ">> 6b  Base externa CDC (opcional, baixa ~20 MB da UCI)"
  $PY -I src/external_download.py && $PY -I src/external_study.py || echo "(estudo externo pulado)"
  echo ">> 6c  Modelo em dois estágios: sondagem, biblioteca de especialistas e validação proxy do leaderboard"
  $PY -I src/probe_structure.py
  $PY -I src/expert_library.py
  $PY -I src/lb_proxy.py --folds 10 --repeats 6 --tag final       --models "ts:svm_nonbio+svm_hp7+svm_hp31:xgb,ts:svm_nonbio+svm_hp7+svm_hp31+svm_hp7d1:xgb,ts:hp7d1_vap@2+hp31_fp@1+hp7d1_nonbio@1+hp31_nonbio@2+hp7d1_vap@0.5+raw_nonbio_b2@1+hp31_fp@0.5:xgb,ts:hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1:xgb,ts:hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2:xgb"
  $PY -I src/lb_proxy.py --cv grouped --tag final --models "ts:svm_nonbio+svm_hp7+svm_hp31:xgb,ts:hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2:xgb"
  echo ">> 6d  3ª rodada: v4 = v3 + família uniforme (unif72), viés de seleção e simulação do privado"
  $PY -I src/lb_proxy.py --folds 10 --repeats 6 --tag v4 --models "ts:@v4:xgb,ts:@unif72:xgb"
  $PY -I src/lb_proxy.py --cv grouped --tag v4 --models "ts:@v4:xgb"
  $PY -I experiments/rodada3/shrink_err.py
  $PY -I experiments/rodada3/hedge_v4.py
fi
echo ">> 7/7 Treino final e submissões"
$PY -I src/train_final.py --selection outputs/final_selection.json --key v4  --out submission_v4.csv
$PY -I src/train_final.py --selection outputs/final_selection.json --key v4  --out submission_v4_t70.csv --thr 0.7
$PY -I src/train_final.py --selection outputs/final_selection.json --key v3  --out submission_v3.csv
$PY -I src/train_final.py --selection outputs/final_selection.json --key v3c --out submission_v3c.csv
$PY -I src/train_final.py --selection outputs/final_selection.json --key lb  --out submission_lb.csv
$PY -I src/train_final.py --selection outputs/final_selection.json --key lb2 --out submission_lb2.csv
if [ -f outputs/ensemble_selection.json ]; then
  $PY -I src/train_final.py --key combined --out submission.csv
  $PY -I src/train_final.py --key f1 --out submission_f1.csv
fi
echo "Pronto: submissions/submission_v4.csv (principal) e submission_v4_t70.csv (segunda seleção)"
