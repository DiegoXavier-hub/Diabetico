"""Modelo em dois estágios que gera submissions/submission.csv.

1. Porteiro de ruído (regra fixa, sem aprendizado): log10(ruído em 1900–2300 cm⁻¹) < −3,8 ⇒ espectro LIMPO;
   caso contrário, RUIDOSO. No treino, os ruidosos são 238 controles e 7 diabetes; os limpos, 62 controles
   e 317 diabetes. Quase todos os erros possíveis estão nos limpos.
2. Ruidosos: XGBoost no espectro inteiro (média de 4 pontos), treinado com o treino completo.
3. Limpos: média de 80 especialistas treinados só com os limpos do treino. Cada especialista é um SVM RBF
   (ou um PLS-DA) sobre uma visão de "textura" do espectro (resíduo de alta frequência, ver
   preprocess.py), com probabilidade calibrada por regressão logística (sigmoide) em CV interna de 5 dobras.
   Os especialistas formam dois grupos com peso igual:
     - SELECIONADOS: 8 especialistas escolhidos por seleção gulosa (repetição = peso);
     - UNIFORME: a família completa de 72 SVMs (6 resíduos × 4 regiões × 3 gammas), sem seleção alguma,
       que "encolhe" a escolha gulosa e reduz o viés de seleção.
4. Probabilidade final p(diabetes); a classe é 1 quando p > LIMIAR (0,70).
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocess import Spectral, noise_level, view

GATE = -3.8      # log10 do ruído que separa limpos de ruidosos (faixa vazia entre −4,0 e −3,8 no treino)
LIMIAR = 0.70    # limiar de p(diabetes) da submissão

# Especialista = "<visão>@<modelo>": modelo numérico g ⇒ SVM RBF com C=10 e gamma = g / nº de atributos;
# "pls20" ⇒ PLS-DA com 20 componentes.
SELECIONADOS = ["hp61_nonbio@1", "hp31_fp@1", "hp7d1_vap@1", "hp61_nonbio@1",
                "hp61_fp@pls20", "hp7d1_vap@1", "hp31_fp@1", "hp7d1_nonbio@2"]
UNIFORME = [f"{h}_{r}@{g}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1")
            for r in ("full", "nonbio", "vap", "fp") for g in ("0.5", "1", "2")]
GRUPOS = [SELECIONADOS, UNIFORME]


class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS-DA binário: regressão PLS sobre y ∈ {0, 1}; o escore é a predição contínua.
    (ClassifierMixin importa: faz a calibração usar dobras estratificadas.)"""

    def __init__(self, n_components=20):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        k = min(self.n_components, X.shape[1], X.shape[0] - 1)
        self.pls_ = PLSRegression(n_components=k, scale=False).fit(X, y.astype(float))
        return self

    def decision_function(self, X):
        return self.pls_.predict(X).ravel()

    def predict(self, X):
        return (self.decision_function(X) > 0.5).astype(int)


def especialista(wn, nome):
    """(visão, classificador calibrado ainda não treinado) a partir de "<visão>@<modelo>"."""
    nome_visao, mdl = nome.split("@")
    v = view(wn, nome_visao)
    nf = v.transform(np.zeros((1, len(wn)))).shape[1]     # nº de atributos da visão
    if mdl.startswith("pls"):
        base = make_pipeline(StandardScaler(), PLSDA(int(mdl[3:])))
    else:
        base = make_pipeline(StandardScaler(), SVC(C=10, gamma=float(mdl) / nf, class_weight="balanced"))
    return v, CalibratedClassifierCV(base, cv=5, method="sigmoid", ensemble=False)


def xgboost(seed=0):
    return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                         colsample_bytree=0.3, tree_method="hist", random_state=seed, n_jobs=4)


class DoisEstagios:
    def __init__(self, wn, seed=0):
        self.wn, self.seed = wn, seed

    def limpos(self, X):
        return np.log10(noise_level(X, self.wn)) < GATE

    def fit(self, X, y):
        low = self.limpos(X)
        # cada especialista distinto é treinado uma vez; repeti-lo numa lista só aumenta o seu peso
        self.especialistas_ = {}
        for nome in dict.fromkeys(n for g in GRUPOS for n in g):
            v, clf = especialista(self.wn, nome)
            self.especialistas_[nome] = (v, clf.fit(v.transform(X[low]), y[low]))
        self.visao_global_ = Spectral(self.wn, bin=4)
        self.global_ = xgboost(self.seed).fit(self.visao_global_.transform(X), y)
        return self

    def predict_proba(self, X):
        """p(diabetes) de cada espectro."""
        low = self.limpos(X)
        p = np.empty(len(X))
        if (~low).any():
            p[~low] = self.global_.predict_proba(self.visao_global_.transform(X[~low]))[:, 1]
        if low.any():
            prob = {nome: clf.predict_proba(v.transform(X[low]))[:, 1]
                    for nome, (v, clf) in self.especialistas_.items()}
            p[low] = np.mean([np.mean([prob[n] for n in g], 0) for g in GRUPOS], 0)
        return p
