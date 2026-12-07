# Detecção de Diabetes por Espectroscopia FTIR — Projeto Final de Mineração de Dados (UFU 2026/2)

Classificação binária de espectros FTIR (controle = 0, diabetes = 1) para a competição Kaggle privada
"Detecção de Diabetes (Projeto final MD)". Métricas: precisão, recall por classe e **F1-macro**.

> **Dados:** a base da competição é de uso exclusivo da disciplina (CC BY-NC-ND) e **não está neste
> repositório**. Coloque-a manualmente em `data/raw/` (ver abaixo).

## Estrutura

```text
.
├── README.md                  este arquivo
├── REGISTRO.md                diário completo: prompts, decisões metodológicas, ações, resultados
├── requirements.txt           dependências (versões fixadas)
├── run_all.sh                 executa tudo em Linux (Fedora/Ubuntu)
├── docs/REVISAO_LITERATURA.md revisão bibliográfica (~30 referências)
├── src/
│   ├── data.py                carregamento (o teste só é lido em train_final.py)
│   ├── eda.py, eda_noise.py   análise exploratória e diagnóstico do atalho de ruído
│   ├── preprocess.py          pré-processamentos espectrais sem estado (região, SG, L2/SNV, binning)
│   ├── models.py              PLS-DA (+VIP), PCA-LDA, logística, SVM, kNN, RF, ET, LightGBM, XGBoost, CatBoost, TabPFN v2
│   ├── cv.py                  StratifiedGroupKFold 5×3 + métricas (geral e subgrupo de baixo ruído)
│   ├── benchmark.py           prep × modelo, salva predições out-of-fold
│   ├── robust.py              transplante de ruído + testes de estresse contrafactuais
│   ├── cnn.py                 CNN 1D residual (PyTorch) com augmentation espectral
│   ├── summarize.py           tabela única de resultados de CV
│   ├── ensemble.py            seleção gulosa de ensemble (Caruana)
│   ├── probe_structure.py     sondagem da estrutura do treino (famílias de espectros, vizinhos)
│   ├── twostage.py            modelo final: porteiro de ruído + especialistas SVM nos limpos (predefinições @v3, @v4)
│   ├── lb_proxy.py            validação que imita o leaderboard (CV estratificada simples) e CV agrupada
│   ├── expert_library.py      biblioteca de especialistas para os limpos + seleção gulosa com validação
│   ├── interpret.py           VIP do PLS-DA e gráfico de escores
│   ├── train_final.py         treino no treino completo + submissões (--thr: limiar de p(DM))
│   ├── external_download.py   baixa a base externa CDC (UCI 891)
│   └── external_study.py      estudo complementar na base CDC
├── experiments/rodada3/       3ª rodada: famílias extras, viés de seleção, simulação do privado (ver LEIAME.md)
├── scripts/phase2.ps1         execução da fase 2 no Windows (desenvolvimento)
├── outputs/                   tabelas, figuras, OOF, logs
└── submissions/               arquivos de submissão (id,class)
```

## Instalação (Linux — Fedora/Ubuntu)

Requisitos: Python 3.12 e ~3 GB livres (PyTorch CPU). Não precisa de GPU.

```bash
# Fedora
sudo dnf install -y python3.12 python3.12-devel gcc gcc-c++
# Ubuntu (22.04+: use o PPA deadsnakes se python3.12 não estiver disponível)
sudo apt install -y python3.12 python3.12-venv build-essential

cd deteccao-diabetes
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

(Alternativa mais rápida: `uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt`.)

Na primeira execução, o TabPFN v2 baixa seus pesos (~100 MB) do Hugging Face (sem login).

## Dados

Baixe o zip da competição (aba *Data* → *Download All*) e extraia em `data/raw/`, mantendo a estrutura:

```text
data/raw/kaggle-training set/kaggle-training set/train_spectra.csv
data/raw/kaggle-test/kaggle-test/test_spectra.csv
```

## Execução

```bash
bash run_all.sh           # pipeline completo: EDA → benchmark → robustez → CNN → TabPFN → ensemble → dois estágios → submissões
bash run_all.sh --quick   # só treina os modelos finais e gera as submissões (principal: submissions/submission_v4.csv)
```

Passos individuais (sempre a partir da raiz do projeto):

```bash
.venv/bin/python -I src/eda.py
.venv/bin/python -I src/benchmark.py --models plsda,svm_lin --preps full_b4,bio_sg_b2
.venv/bin/python -I src/cnn.py --prep full_sg_b4 --transplant
.venv/bin/python -I src/summarize.py
.venv/bin/python -I src/ensemble.py
.venv/bin/python -I src/lb_proxy.py --folds 10 --repeats 6 --models "ts:svm_nonbio+svm_hp7+svm_hp31:xgb"
.venv/bin/python -I src/expert_library.py
.venv/bin/python -I src/lb_proxy.py --folds 10 --repeats 6 --tag v4 --models "ts:@v4:xgb,ts:@unif72:xgb"
.venv/bin/python -I src/train_final.py --selection outputs/final_selection.json --key v4 --out submission_v4.csv
.venv/bin/python -I src/train_final.py --selection outputs/final_selection.json --key v4 --out submission_v4_t70.csv --thr 0.7
```

## Metodologia (resumo)

Detalhes, justificativas e todos os números estão em [REGISTRO.md](REGISTRO.md).

1. **Regra do teste:** o conjunto de teste só é lido em `train_final.py`, depois de todas as decisões.
   Toda validação é feita por subdivisão do treino.
2. **Validação:** StratifiedGroupKFold 5-fold × 3 repetições. Os grupos vêm de agrupamento hierárquico por
   correlação (espectros quase idênticos ficam no mesmo fold). Hiperparâmetros por CV interna (nested).
3. **Achado central — atalho de ruído:** o ruído nas regiões sem sinal biológico é bimodal e quase determina a
   classe (AUC 0,87 sozinho; cluster ruidoso = 97% controle). Avaliamos todo modelo em duas frentes:
   F1-macro geral e acurácia balanceada **dentro do subgrupo de baixo ruído**, além de **testes de estresse
   contrafactuais**.
4. **Modelos:** PLS-DA (com VIP), PCA-LDA, logística, SVM linear/RBF, kNN, RF, Extra Trees, LightGBM,
   XGBoost, CatBoost, **TabPFN v2** (Nature 2025) e **CNN 1D residual** com augmentation espectral e
   **transplante de ruído**.
5. **Seleção (1ª fase):** ensemble por média de probabilidades, escolhido por seleção gulosa com o escore
   `0,5·F1-macro + 0,5·acurácia balanceada no baixo ruído`, regra fixada antes de ver os resultados.
6. **Meta de F1-macro ≥ 0,96447 no leaderboard privado (2ª fase):** como o teste é uma partição aleatória
   do mesmo conjunto, passamos a validar também com CV estratificada simples (`src/lb_proxy.py`, 10 dobras ×
   6 repetições), que imita o leaderboard. A sondagem mostrou que todos os erros estavam nos espectros de
   baixo ruído e que, ali, a classe aparece na **textura fina** do espectro (resíduo X − SG(X)) e nas
   regiões sem bioquímica, compatível com uma impressão digital de sessão de aquisição. Daí o **modelo em
   dois estágios** (`src/twostage.py`): um porteiro fixo de ruído manda os ruidosos para um XGBoost global
   e os limpos para especialistas calibrados. A versão final (v3) usa especialistas escolhidos por uma
   biblioteca de 240 configurações (`src/expert_library.py`: 40 visões × SVM/logística/PLS-DA), com
   seleção gulosa numa semente e validação em outra. Eles olham o resíduo de janela larga nas regiões não
   biológicas, o resíduo de janela 31 na impressão digital (900–1800 cm⁻¹) e a derivada do resíduo fino
   nas faixas de vapor d'água. A escolha final seguiu a regra "maior F1 médio na CV 10×6"; nada foi
   escolhido pela nota pública.
7. **3ª rodada (busca do piso):**
   - *Origem da base.* O formato (3736 pontos, 399–4000 cm⁻¹, Jasco) e a proporção de classes (300/324 =
     500/540) coincidem com a base pública de saliva ATR-FTIR de Sanchez-Brito et al. (2022), um espectro
     por pessoa, coletada em sessões diárias ao longo de um ano. **Ela não foi baixada nem usada**: se a nossa
     base deriva dela, os espectros reais do teste estão lá com rótulo, e usá-la seria treinar com o teste.
     Do artigo usamos só conhecimento de domínio (não há réplicas reais; a "impressão digital de sessão" vem
     da coleta ao longo do ano).
   - *A base é a 1ª derivada da absorbância* (a integral reconstrói amida I/II, CH e OH). Testamos visões
     no domínio de absorbância, posição/largura de bandas, resíduos normalizados, outros kernels, MKL,
     MiniRocket (`aeon`) e o modelo de fundação **TabICL** (baixado do Hugging Face). O TabICL chega ao
     nível do melhor SVM (AUC 0,97 nos limpos), mas nada acrescenta ao ensemble (`experiments/rodada3/`).
   - *Viés de seleção.* Escolhendo especialistas numa metade dos limpos e avaliando na outra, a AUC de 0,984
     do v3 cai para ~0,972: a seleção gulosa se ajusta às amostras. Uma família inteira de 72 SVMs de resíduo
     **sem seleção** erra menos fora da amostra que o guloso, e a mistura das duas (v4) erra menos ainda
     (−0,66 ± 0,15 erros por 190 limpos; melhor em 70% das partições). Daí o **v4 = v3 + unif72, peso igual**.
   - *Tamanho do privado.* As notas públicas só são compatíveis com 254 espectros no placar público; o piso
     0,96447 corresponde a 9 erros em 254. O privado tem **110 espectros** e o piso exige **no máximo 3 erros**.
   - *Duas seleções finais.* A nota privada é a melhor das duas. A segunda é o mesmo v4 com limiar 0,70
     (chama de controle os limítrofes), escolhida por simulação do privado sobre as predições fora da dobra.

## Resultados

### Modelo final (dois estágios) — submissão principal

| Modelo | F1-macro (CV aleatória 10×6) | Erros em 624 | Recall DM | Recall ctrl | F1-macro (CV agrupada 5×3) |
|---|---|---|---|---|---|
| XGBoost global (referência) | 0,927 (10×3) | 45,7 | 0,958 | 0,893 | 0,914 |
| SVM RBF global (referência) | 0,944 (10×3) | 35,0 | 0,942 | 0,946 | 0,888 |
| Dois estágios lb: SVM não-bio + hp7 + hp31 | 0,966 ± 0,004 | 21,0 | 0,977 | 0,955 | 0,938 |
| Dois estágios lb2: + hp7d1 (4 visões) | 0,965 ± 0,003 | 21,8 | 0,974 | 0,955 | — |
| Dois estágios v3: 8 especialistas escolhidos na biblioteca | 0,969 ± 0,004 | 19,2* | 0,982 | 0,956 | 0,938 |
| Dois estágios unif72: 72 SVMs de resíduo, sem seleção | 0,966 | 21,5 | 0,979 | 0,951 | — |
| **Dois estágios v4: v3 + unif72 (peso igual)** | **0,968 ± 0,004** | **20,2** | 0,981 | 0,954 | 0,937 |

\* Otimista: os especialistas do v3 foram escolhidos olhando essas mesmas amostras. No teste de seleção em
metades (escolher numa metade dos limpos, contar erros na outra), o procedimento do v3 erra 8,93 por 190
limpos, o unif72 8,49 e o v4 8,28. Por isso o v4 é a principal, pela regra registrada antes de ver a CV
(F1 do v4 a menos de 0,002 do v3).

**Placar público informado** (não usado para escolher nada): lb 0,95261 (12 erros em 254) e lb2 0,95654
(11 erros). Essas notas só são compatíveis com um placar público de 254 espectros; o privado tem 110.

Submissões (no Kaggle, envie as duas e marque-as como seleções finais; a nota privada usa a melhor):

- `submissions/submission_v4.csv`: **principal** (limiar 0,5).
- `submissions/submission_v4_t70.csv`: **segunda seleção**, mesmo modelo com limiar 0,70. Muda 11 espectros
  limítrofes para controle. Em média erra um pouco mais, mas acerta justamente quando o privado tem
  controles limítrofes, o principal modo de falha da principal.
- `submissions/submission_v3.csv`, `submission_v3c.csv`, `submission_lb.csv`, `submission_lb2.csv`: versões
  anteriores. O v4 difere delas em 2, 4, 4 e 3 espectros.

**Chance de passar o piso (não há garantia):** o privado tem 110 espectros, e 4 erros já dão F1 ≈ 0,9636.
Com a taxa de erro da CV (3,2%), uma submissão passa com probabilidade ≈ 0,52; com a taxa sugerida pelo
placar público (≈ 4,5%), ≈ 0,26. A segunda seleção soma uns 7 a 10 pontos (simulação de 30 mil sorteios
de 110 espectros das predições fora da dobra). O limite vem dos controles limpos: o modelo erra ~20% deles
(~11 no privado), e parte provavelmente é de controles com perfil salivar de diabetes.

**Ressalva:** o sinal que o especialista usa nos limpos é, em boa parte, de aquisição (vapor d'água,
textura fina), não de bioquímica. Ele vale no teste da competição porque o teste vem do mesmo conjunto.
Num conjunto externo de outra origem, o ensemble robusto da 1ª fase (`submission.csv`) tende a ser mais
confiável.

### 1ª fase — benchmark e ensembles

Todas as métricas abaixo vêm da CV agrupada 5×3 no **treino** (predições fora da dobra). "Bal. acc. limpo" é a
acurácia balanceada só nos 379 espectros de baixo ruído, onde o atalho não ajuda. Tabela completa:
`outputs/leaderboard_cv.csv`; histórico de cada decisão: [REGISTRO.md](REGISTRO.md).

| Modelo | Pré-processamento | F1-macro | Recall DM | Recall ctrl | AUC | Bal. acc. limpo |
|---|---|---|---|---|---|---|
| XGBoost | espectro inteiro | 0,914 | 0,952 | 0,873 | 0,970 | 0,677 |
| LightGBM | espectro inteiro | 0,912 | 0,958 | 0,864 | 0,972 | 0,653 |
| SVM RBF + transplante | espectro inteiro | 0,895 | 0,922 | 0,868 | 0,960 | 0,713 |
| TabPFN v2 | espectro inteiro | 0,891 | 0,959 | 0,820 | 0,961 | 0,659 |
| CNN 1D residual | inteiro + Savitzky–Golay | 0,891 | 0,931 | 0,849 | 0,945 | 0,614 |
| PLS-DA | espectro inteiro | 0,874 | 0,958 | 0,788 | 0,950 | 0,675 |
| SVM linear + transplante | espectro inteiro | 0,869 | 0,944 | 0,790 | 0,932 | 0,767 |
| PLS-DA + transplante | regiões biológicas | 0,862 | 0,901 | 0,821 | 0,924 | 0,774 |

**Ensembles finais** (média de probabilidades, seleção gulosa sobre as OOF, `src/ensemble.py`):

| | Ensemble robusto — **padrão** | Ensemble máx. F1 |
|---|---|---|
| Objetivo | 0,5·F1 + 0,5·bal. acc. limpo (regra registrada antes) | só F1-macro |
| Membros | SVM linear + transpl. ×2, PLS-DA bio, PLS-DA bio + transpl. | XGBoost ×2, SVM RBF, SVM RBF + transpl. |
| F1-macro | 0,886 | 0,922 |
| Precisão macro | 0,895 | 0,926 |
| Recall diabetes / controle | 0,954 / 0,814 | 0,963 / 0,879 |
| AUC | 0,958 | 0,974 |
| Bal. acc. limpo | **0,786** | 0,704 |
| Arquivo | `submissions/submission.csv` | `submissions/submission_f1.csv` |

As métricas dos ensembles são levemente otimistas, porque a seleção usou as mesmas OOF que a avaliam.
As duas submissões concordam em 95,1% do teste (18 de 364 espectros diferem).

Esses dois arquivos foram superados pelo modelo em dois estágios no critério da competição. Ficam como
referência: o `submission.csv` é o mais robusto a mudanças de aquisição.

Figuras em `outputs/figures/`: espectros médios, ruído bimodal, VIP do PLS-DA, escores do PLS-DA e o
gráfico F1 × robustez (`tradeoff_f1_vs_robustez.png`).

## Base externa (extra)

`src/external_study.py` aplica a mesma metodologia à base real **CDC Diabetes Health Indicators**
(BRFSS 2015, 253.680 pessoas, UCI id 891). Por ser tabular (questionário), ela **não é misturada** aos
espectros FTIR; serve como estudo complementar.

Resultados (CV estratificada 5-fold; limiar escolhido por F1-macro numa validação interna de 20%):

| Modelo | F1-macro | Recall DM | Recall ctrl | AUC |
|---|---|---|---|---|
| PLS-DA (8 componentes) | 0,670 | 0,514 | 0,872 | 0,819 |
| Regressão logística | 0,673 | 0,523 | 0,872 | 0,822 |
| LightGBM | 0,680 | 0,524 | 0,879 | 0,829 |
| XGBoost | 0,680 | 0,523 | 0,880 | 0,829 |
| CatBoost | 0,681 | 0,512 | 0,885 | 0,830 |
| TabPFN v2 (treino subamostrado: 5 mil; 2 folds) | 0,661 | 0,458 | 0,891 | 0,821 |

A AUC de 0,82–0,83 está na faixa publicada para essa base. Boosting ganha cerca de 1 ponto de F1 sobre
a logística: num questionário, o teto vem da informação disponível, não do modelo. Variáveis mais
importantes no LightGBM (ganho): pressão alta, saúde geral autorrelatada, IMC, idade e colesterol alto
(`outputs/external/cdc_lgbm_importance.csv`).
