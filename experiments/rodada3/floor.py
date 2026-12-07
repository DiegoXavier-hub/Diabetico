import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
def f1m(tp, fn, fp, tn):
    f1p = 2*tp/(2*tp+fp+fn) if tp else 0
    f1n = 2*tn/(2*tn+fn+fp) if tn else 0
    return (f1p + f1n) / 2
for n in (110, 254, 364):
    hits = []
    for P in range(int(0.40*n), int(0.66*n)+1):
        N = n - P
        for fn in range(0, 20):
            for fp in range(0, 20):
                if round(f1m(P-fn, fn, fp, N-fp), 5) == 0.96447:
                    hits.append((P, fn, fp))
    print(n, "->", hits[:30], "..." if len(hits) > 30 else "")
# F1 por nº de erros no privado (n=110, P~57)
for P in (55, 57, 59):
    row = []
    for k in range(0, 7):
        best = max(f1m(P-fn, fn, k-fn, 110-P-(k-fn)) for fn in range(0, k+1))
        worst = min(f1m(P-fn, fn, k-fn, 110-P-(k-fn)) for fn in range(0, k+1))
        row.append(f"{k}:{worst:.4f}-{best:.4f}")
    print("n=110 P=", P, " ".join(row))
