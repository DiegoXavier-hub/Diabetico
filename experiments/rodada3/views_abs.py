import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Visões no domínio de absorbância (integral da 1ª derivada fornecida), sem estado."""
import numpy as np
from scipy.signal import savgol_filter

REG = {"fp": [(900, 1800)], "bio": [(900, 1800), (2800, 3050)], "wide": [(900, 1800), (2800, 3700)],
       "am": [(1480, 1720)], "lip": [(1700, 1780), (2800, 3050)], "carb": [(950, 1200)],
       "mid": [(900, 3800)]}
BANDS = [(950, 1000), (1000, 1060), (1060, 1100), (1100, 1180), (1180, 1290), (1290, 1360), (1360, 1430),
         (1430, 1480), (1480, 1590), (1590, 1720), (1720, 1780), (2800, 2880), (2880, 2990), (2990, 3100),
         (3100, 3600)]

def integ(X, wn, lo, hi):
    """Absorbância na região [lo, hi]: cumsum da derivada, com linha de base linear entre as pontas."""
    m = (wn >= lo) & (wn <= hi)
    S = np.cumsum(X[:, m], axis=1)
    S = S - S[:, :1]
    t = np.linspace(0, 1, S.shape[1])[None, :]
    return S - t * S[:, -1:], wn[m]

def absorb(X, wn, reg="fp", norm="snv", bin=2, sg=None):
    parts = []
    for lo, hi in REG[reg]:
        A, w = integ(X, wn, lo, hi)
        if sg:
            A = savgol_filter(A, sg, 2, axis=1)
        if bin > 1:
            n = (A.shape[1] // bin) * bin
            A = A[:, :n].reshape(len(A), -1, bin).mean(2)
        parts.append(A)
    Z = np.hstack(parts)
    if norm == "snv":
        Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    elif norm == "l2":
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    elif norm == "am1":
        A1, _ = integ(X, wn, 1480, 1720)
        Z = Z / A1.max(1, keepdims=True)
    elif norm == "area":
        A1, _ = integ(X, wn, 900, 1800)
        Z = Z / np.abs(A1).sum(1, keepdims=True) * A1.shape[1]
    return Z

def band_feats(X, wn, kind="ratio"):
    """Áreas de bandas (absorbância com linha de base 900–1800 e 2800–3700); razões log para amida I."""
    Afp, wfp = integ(X, wn, 900, 1800)
    Ahi, whi = integ(X, wn, 2750, 3700)
    A = np.hstack([Afp, Ahi]); w = np.concatenate([wfp, whi])
    areas = np.stack([A[:, (w >= lo) & (w < hi)].sum(1) for lo, hi in BANDS], 1)
    if kind == "ratio":
        am1 = areas[:, BANDS.index((1590, 1720))][:, None]
        return np.log(np.clip(areas, 1e-6, None) / np.clip(am1, 1e-6, None))
    if kind == "pairs":
        L = np.log(np.clip(areas, 1e-6, None))
        i, j = np.triu_indices(L.shape[1], 1)
        return L[:, i] - L[:, j]
    return areas
