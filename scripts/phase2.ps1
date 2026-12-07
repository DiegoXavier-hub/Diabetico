# Fase 2 (Windows/dev): robustez, CNN, TabPFN e estudo externo — em sequência para não disputar CPU
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
& $py -I src\robust.py --models plsda,svm_lin,logreg,svm_rbf,lgbm,xgb --preps full_b4,bio_sg_b2 --aug none --tag none *> outputs\robust_none.log
& $py -I src\robust.py --models plsda,svm_lin,logreg,svm_rbf,lgbm,xgb --preps full_b4,bio_sg_b2 --aug tp --tag tp *> outputs\robust_tp.log
& $py -I src\cnn.py --prep full_sg_b4 *> outputs\cnn_full.log
& $py -I src\cnn.py --prep full_sg_b4 --transplant *> outputs\cnn_full_tp.log
# variantes bio_sg_b2 da CNN foram interrompidas (ver REGISTRO.md) e removidas daqui
& $py -I src\benchmark.py --models tabpfn --preps full_b4,bio_sg_b2 --jobs 4 --tag tabpfn *> outputs\benchmark_tabpfn.log
& $py -I src\external_study.py *> outputs\external_study.log
"done" | Out-File outputs\phase2.done
