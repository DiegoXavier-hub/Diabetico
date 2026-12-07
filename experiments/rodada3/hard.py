import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import numpy as np
from scipy.stats import rankdata
from common import Xc, yc, idc, wn, X, y, low, Spectral, view_kwargs, noise_level
from views_abs import integ
base = np.load("oof_base.npz")
E = np.concatenate([base["ENS_v3|sel"], base["ENS_v3|val"]])  # 8 x n
m = E.mean(0)
# rank of each control among DMs: fraction of DMs with lower score
dm = m[yc == 1]
frac = np.array([(dm < s).mean() for s in m])
nl = np.log10(noise_level(Xc, wn))
A1, _ = integ(Xc, wn, 1480, 1720); am1 = A1.max(1)
ctrl = np.where(yc == 0)[0]
order = ctrl[np.argsort(-m[ctrl])]
print("controles limpos ordenados pelo escore médio do v3 (frac DM abaixo dele):")
print(" id     escore  fracDM<  log10ruido  amidaI   minmax_escore")
for i in order[:20]:
    print(f"{idc[i]} {m[i]: .2f}  {frac[i]:.2f}   {nl[i]:.3f}   {am1[i]:.3f}   [{E[:, i].min(): .2f},{E[:, i].max(): .2f}]")
print("...")
print("noise quantiles clean ctrl", np.percentile(nl[yc==0], [0, 25, 50, 75, 100]).round(3))
print("noise quantiles clean DM  ", np.percentile(nl[yc==1], [0, 25, 50, 75, 100]).round(3))
print("amide I height ctrl", np.percentile(am1[yc==0], [0, 25, 50, 75, 100]).round(3))
print("amide I height DM  ", np.percentile(am1[yc==1], [0, 25, 50, 75, 100]).round(3))
hard = order[:12]
print("hard ctrl noise", nl[hard].round(3))
dmo = np.where(yc == 1)[0]; dmo = dmo[np.argsort(m[dmo])]
print("DM limpos com menor escore:")
for i in dmo[:8]:
    print(f"{idc[i]} {m[i]: .2f} ruido {nl[i]:.3f} amidaI {am1[i]:.3f}")
np.save("hard_idx.npy", hard)
