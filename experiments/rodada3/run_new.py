import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Novas famílias nos limpos (protocolo da biblioteca). Saída: oof_new.npz."""
import time, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import laplacian_kernel, rbf_kernel
from sklearn.decomposition import PCA
from common import Xc, yc, wn, Spectral, view_kwargs, oof_scores, auc

TOP = ["hp61_nonbio", "hp7d1_vap", "hp7d1_nonbio", "hp31_fp", "hp61_full", "hp7_full", "raw_nonbio_b2", "hp31_nonbio"]
VIEWS = {v: Spectral(wn, **view_kwargs(v)).transform(Xc) for v in TOP}

def svm(C, g):
    return lambda nf: make_pipeline(StandardScaler(), SVC(C=C, gamma=g / nf))

class PreK:
    """SVM com kernel pré-computado; recebe matrizes de kernel."""
    def __init__(self, C): self.C = C
    def fit(self, K, y): self.m = SVC(C=self.C, kernel="precomputed").fit(K, y); return self
    def decision_function(self, K): return self.m.decision_function(K)

def kern_view(views, kind="rbf", g=1.0):
    """Função de dobra: padroniza cada visão no treino, kernel por visão, média dos kernels."""
    def F(Xtr, Xva, ytr):
        Ktr, Kva = 0, 0
        for v in views:
            p = Spectral(wn, **view_kwargs(v))
            A, B = p.transform(Xtr), p.transform(Xva)
            sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
            gg = g / A.shape[1]
            kf = rbf_kernel if kind == "rbf" else laplacian_kernel
            gg = gg if kind == "rbf" else g / A.shape[1] ** 0.5 / 10
            Ktr = Ktr + kf(A, A, gamma=gg); Kva = Kva + kf(B, A, gamma=gg)
        return Ktr / len(views), Kva / len(views)
    return F

JOBS = []
# (a) SVM: C e gamma
for v in TOP:
    for C in (1, 3, 30, 100):
        for g in (0.5, 1, 2):
            JOBS.append((f"{v}@svmC{C}g{g}", VIEWS[v], svm(C, g)))
# (b) Laplaciano por visão
for v in TOP:
    for g in (0.3, 1, 3):
        def lapF(Xtr, Xva, ytr, v=v, g=g):
            p = Spectral(wn, **view_kwargs(v)); A, B = p.transform(Xtr), p.transform(Xva)
            sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
            gg = g / A.shape[1] ** 0.5 / 10
            return laplacian_kernel(A, A, gamma=gg), laplacian_kernel(B, A, gamma=gg)
        JOBS.append((f"{v}@lap{g}", lapF, lambda nf: PreK(10)))
# (c) média de kernels RBF (MKL simples) sobre combinações das melhores visões
COMBOS = {"k3": ["hp61_nonbio", "hp31_fp", "hp7d1_vap"],
          "k4": ["hp61_nonbio", "hp31_fp", "hp7d1_vap", "hp7d1_nonbio"],
          "k6": ["hp61_nonbio", "hp31_fp", "hp7d1_vap", "hp7d1_nonbio", "hp61_full", "raw_nonbio_b2"]}
for cn, vs in COMBOS.items():
    for C in (3, 10, 30):
        for g in (0.5, 1, 2):
            JOBS.append((f"{cn}@mkl_rbfC{C}g{g}", kern_view(vs, "rbf", g), lambda nf, C=C: PreK(C)))
# (d) logística com C maior e L1
for v in TOP:
    for C in (0.1, 1):
        JOBS.append((f"{v}@lrC{C}", VIEWS[v], lambda nf, C=C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))))
    JOBS.append((f"{v}@lrL1", VIEWS[v], lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=5000))))
# (e) kNN por correlação (z-score por espectro) — escore = fração de vizinhos DM
for v in ["hp7d1_vap", "hp61_nonbio", "hp7_full"]:
    for k in (5, 15):
        JOBS.append((f"{v}@knn{k}", VIEWS[v], lambda nf, k=k: make_pipeline(StandardScaler(), KNeighborsClassifier(k, metric="cosine", weights="distance"))))

def run(name, F, fac):
    return name, oof_scores(F, fac)
t0 = time.time()
res = dict(Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 10)(delayed(run)(*j) for j in JOBS))
rows = sorted(((k, auc(o["sel"]), auc(o["val"])) for k, o in res.items()), key=lambda r: -r[1])
for r in rows[:45]:
    print(f"{r[0]:34s} sel {r[1]:.4f} val {r[2]:.4f}")
np.savez("oof_new.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
print(f"{len(res)} configs, {time.time()-t0:.0f}s")
