"""Modelo em dois estágios: porteiro de ruído (sem estado) + especialista para espectros limpos.

Motivação (REGISTRO, etapa da meta 0,96447): os erros do melhor ensemble estão quase todos nos
espectros de baixo ruído (62 controles × 317 diabetes). Um classificador treinado só nesse subgrupo
aprende o que separa as classes ali, em vez de gastar capacidade no atalho de ruído.

- Porteiro: log10 do ruído na região 1900–2300 cm⁻¹ (`noise_level`) < `gate` ⇒ espectro "limpo".
  É uma regra fixa por espectro (limiar escolhido na EDA, no treino), sem parâmetros aprendidos.
- Ruidosos: modelo global (`noisy`) treinado em todo o treino.
- Limpos: especialista (`clean`) treinado só nos limpos do treino, com probabilidades calibradas
  (sigmoide, CV interna de 5 dobras), para que o limiar 0,5 aproxime o mínimo de erros.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from models import PLSDA, build  # noqa: E402
from preprocess import BIO_REGIONS, NONBIO_REGIONS, PREPROCS, Spectral, noise_level  # noqa: E402

GATE = -3.8

# especialistas para os limpos: (kwargs de Spectral, fábrica do estimador recebendo n_features)
CLEAN_EXPERTS = {
    # SVM RBF nas regiões sem bioquímica (impressão digital de aquisição)
    "svm_nonbio": (dict(regions=NONBIO_REGIONS, bin=2),
                   lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0 / nf,
                                                                        class_weight="balanced"))),
    # SVM RBF só no resíduo de alta frequência (textura fina do ruído)
    "svm_hp31": (dict(regions=NONBIO_REGIONS, hp=31),
                 lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0 / nf,
                                                                      class_weight="balanced"))),
    # SVM RBF no resíduo fino (janela 5 e 7) do espectro inteiro: textura de aquisição
    "svm_hp5": (dict(hp=5),
                lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0 / nf,
                                                                     class_weight="balanced"))),
    "svm_hp7": (dict(hp=7),
                lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0 / nf,
                                                                     class_weight="balanced"))),
    # idem, sobre a diferença de primeira ordem do resíduo hp7
    "svm_hp7d1": (dict(hp=7, diff=True),
                  lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=1.0 / nf,
                                                                       class_weight="balanced"))),
    # SVM RBF no espectro inteiro
    "svm_full": (dict(bin=4),
                 lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=30, gamma=0.3 / nf,
                                                                      class_weight="balanced"))),
    # logística no espectro inteiro
    "lr_full": (dict(bin=4),
                lambda nf, seed: make_pipeline(StandardScaler(), LogisticRegression(
                    C=0.1, class_weight="balanced", max_iter=5000))),
    # PLS-DA só nas regiões biológicas (referência química)
    "plsda_bio": (dict(regions=BIO_REGIONS, sg=(15, 2), bin=2), None),
    # TabPFN v2 sobre PCA das regiões sem bioquímica
    "tabpfn_nonbio": (dict(regions=NONBIO_REGIONS, bin=2), "tabpfn"),
}


# Especialistas parametrizados "<visão>@<modelo>" (REGISTRO, etapa "placar público da 2ª fase").
# Visão, lida do nome: raw_<reg>_b2 | d1_<reg>_b2 (diferença) | hp<N>_<reg> (resíduo X − SG(X, N, 2)) |
# hp<N>d1_<reg> (diferença do resíduo). Regiões: full, nonbio, vap (linhas de vapor d'água), fp (900–1800), bio.
# Modelo: número g ⇒ SVM RBF (C=10, gamma = g / n_features); "lr" ⇒ logística (C=0,01); "plsK" ⇒ PLS-DA K comp.
VAP_REGIONS = [(1300, 2300), (3500, 5000)]
REGION_SETS = {"full": None, "nonbio": NONBIO_REGIONS, "vap": VAP_REGIONS, "fp": [(900, 1800)], "bio": BIO_REGIONS}


# Predefinições nomeadas (3ª rodada, REGISTRO "busca do piso"). Uso na especificação: "@<nome>".
# "|" separa GRUPOS: cada grupo é a média dos seus especialistas (repetição = peso) e os grupos entram
# com peso igual na média final.
_UNIF72 = "+".join(f"{h}_{r}@{g}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1")
                   for r in ("full", "nonbio", "vap", "fp") for g in ("0.5", "1", "2"))
PRESETS = {
    "v3": "hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2",
    "v3c": "hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1",
    # família inteira de SVMs no resíduo (6 resíduos × 4 regiões × 3 gammas), SEM seleção
    "unif72": _UNIF72,
}
PRESETS["v4"] = PRESETS["v3"] + "|" + PRESETS["unif72"]


def expand_groups(spec):
    """'@v4' -> [[membros do v3], [membros do unif72]]; 'a+b' -> [['a', 'b']]."""
    if spec.startswith("@"):
        spec = PRESETS[spec[1:]]
    return [g.split("+") for g in spec.split("|")]


def view_kwargs(view):
    kind, reg = view.split("_")[0], view.split("_")[1]
    kw = dict(regions=REGION_SETS[reg])
    if kind == "raw":
        kw["bin"] = 2
    elif kind == "d1":
        kw.update(bin=2, diff=True)
    elif kind.startswith("hp"):
        d1 = kind.endswith("d1")
        kw["hp"] = int(kind[2:-2] if d1 else kind[2:])
        kw["diff"] = d1
    else:
        raise ValueError(view)
    return kw


def _expert_spec(name):
    """(kwargs de Spectral, fábrica) de um especialista nomeado ou parametrizado "<visão>@<modelo>"."""
    if "@" not in name:
        return CLEAN_EXPERTS[name]
    view, mdl = name.split("@")
    if mdl == "lr":
        fac = lambda nf, seed: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
    elif mdl.startswith("pls"):
        k = int(mdl[3:])
        fac = lambda nf, seed: make_pipeline(StandardScaler(), PLSDA(k))
    else:
        g = float(mdl)
        fac = lambda nf, seed: make_pipeline(StandardScaler(), SVC(C=10, gamma=g / nf, class_weight="balanced"))
    return view_kwargs(view), fac


def _clean_estimator(name, nf, seed):
    kw, fac = _expert_spec(name)
    if fac is None:
        return build("plsda", seed)
    if fac == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        return make_pipeline(StandardScaler(), PCA(100, random_state=seed),
                             TabPFNClassifier.create_default_for_version(
                                 ModelVersion.V2, random_state=seed, n_estimators=8, device="cpu"))
    return CalibratedClassifierCV(fac(nf, seed), cv=5, method="sigmoid", ensemble=False)


class _ZFusion:
    """Fusão por escores: cada especialista (SVM sem calibração) dá um escore de decisão, padronizado
    pela média/desvio dos seus escores no próprio treino; a média dos escores padronizados é calibrada
    UMA vez (logística 1D) com escores fora da dobra de uma CV interna de 5 dobras."""

    def __init__(self, wn, names, seed=0):
        self.wn, self.names, self.seed = wn, names, seed

    def _fit_experts(self, X, y):
        fitted = {}
        for name in dict.fromkeys(self.names):
            kw, fac = _expert_spec(name)
            prep = Spectral(self.wn, **kw)
            F = prep.transform(X)
            m = fac(F.shape[1], self.seed).fit(F, y)
            st = np.ravel(m.decision_function(F))
            fitted[name] = (prep, m, st.mean(), st.std() + 1e-12)
        return [fitted[n] for n in self.names]          # repetição = peso

    @staticmethod
    def _score(experts, X):
        return np.mean([(np.ravel(m.decision_function(prep.transform(X))) - mu) / sd for prep, m, mu, sd in experts], 0)

    def fit(self, X, y):
        from sklearn.model_selection import StratifiedKFold
        oof = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=self.seed).split(X, y):
            oof[va] = self._score(self._fit_experts(X[tr], y[tr]), X[va])
        self.cal_ = LogisticRegression(C=1e4).fit(oof[:, None], y)
        self.experts_ = self._fit_experts(X, y)
        return self

    def predict_proba(self, X):
        return self.cal_.predict_proba(self._score(self.experts_, X)[:, None])


class TwoStage(BaseEstimator, ClassifierMixin):
    """`clean` aceita vários especialistas separados por "+", grupos separados por "|" (peso igual entre
    grupos) ou uma predefinição "@nome" (PRESETS). fusion="prob": média das probabilidades calibradas;
    fusion="z": média dos escores padronizados, calibrada uma vez (_ZFusion)."""

    def __init__(self, wn, clean="svm_nonbio", noisy="xgb", noisy_prep="full_b4", gate=GATE, seed=0,
                 fusion="prob"):
        self.fusion = fusion
        self.wn = wn
        self.clean = clean
        self.noisy = noisy
        self.noisy_prep = noisy_prep
        self.gate = gate
        self.seed = seed

    def _low(self, X):
        return np.log10(noise_level(X, self.wn)) < self.gate

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        low = self._low(X)
        self.experts_ = []
        groups = expand_groups(self.clean)
        if self.fusion == "z":
            self.zf_ = _ZFusion(self.wn, [n for g in groups for n in g], self.seed).fit(X[low], y[low])
        self.fitted_ = {}
        for name in ([] if self.fusion == "z" else dict.fromkeys(n for g in groups for n in g)):
            prep = Spectral(self.wn, **_expert_spec(name)[0])
            Fc = prep.transform(X[low])
            self.fitted_[name] = (prep, _clean_estimator(name, Fc.shape[1], self.seed).fit(Fc, y[low]))
        # repetição de um especialista no nome (seleção gulosa com reposição) = peso na média do grupo;
        # grupos separados por "|" têm peso igual entre si
        self.groups_ = [[self.fitted_[n] for n in g] for g in groups] if self.fusion != "z" else []
        self.experts_ = [e for g in self.groups_ for e in g]
        self.nprep_ = Spectral(self.wn, **PREPROCS[self.noisy_prep])
        self.noisy_ = build(self.noisy, self.seed).fit(self.nprep_.transform(X), y)
        return self

    def predict_proba(self, X):
        low = self._low(X)
        p = np.empty(len(X))
        if (~low).any():
            p[~low] = self.noisy_.predict_proba(self.nprep_.transform(X[~low]))[:, 1]
        if low.any():
            if self.fusion == "z":
                p[low] = self.zf_.predict_proba(X[low])[:, 1]
            else:
                cache = {}  # especialista repetido: prediz uma vez

                def pr(prep, m):
                    if id(m) not in cache:
                        cache[id(m)] = m.predict_proba(prep.transform(X[low]))[:, 1]
                    return cache[id(m)]
                p[low] = np.mean([np.mean([pr(prep, m) for prep, m in g], 0) for g in self.groups_], 0)
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
