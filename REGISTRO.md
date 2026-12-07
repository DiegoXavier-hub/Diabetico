# REGISTRO DO PROJETO — Detecção de Diabetes via Espectroscopia FTIR

Arquivo de memória do projeto. **Tudo é registrado aqui**: cada prompt do usuário (literal),
cada decisão metodológica (com justificativa) e cada ação executada (com resultado).
Entradas em ordem cronológica. Formato: `[data] TIPO — descrição`.

Tipos: `PROMPT` (texto literal do usuário) · `AÇÃO` (o que foi feito) · `DECISÃO` (escolha
metodológica + porquê) · `RESULTADO` (números/saídas) · `PESQUISA` (artigos/projetos consultados)
· `PENDÊNCIA` (bloqueios e o que falta).

---

## Contexto fixo (extraído de rules.md)

- Disciplina: Mineração de Dados 2026/2 (FACOM39803, UFU), prof. Murillo G. Carneiro.
- Competição Kaggle privada "Detecção de Diabetes (Projeto final MD)".
- Problema: classificação binária de espectros **FTIR** — controle (0) vs diabetes (1).
- Base contém espectros **reais e artificiais**. Uso exclusivo na disciplina: **não compartilhar
  nem publicar a base** (licença CC BY-NC-ND 4.0).
- Treino e teste já separados. **O teste NÃO pode ser usado em nenhuma etapa de treino ou validação.**
  Validação deve vir de subdivisão do treino. Haverá ainda um **terceiro conjunto externo**.
- Métricas: Precisão, Recall (Diabetes), Recall (Controle) e **F1-macro** (métrica do leaderboard).
- Arquivos: `kaggle-training set`, `kaggle-test`, `submission_template.csv` (colunas `id,class`;
  ids 10003–11039, ~364 linhas).
- Regra: sem colaboração entre equipes; cada aluno é uma equipe.
- Entrega: pasta com tudo para rodar em Linux (Fedora/Ubuntu) + README detalhado + slides.
- Papers indicados pelo professor (IEEE): 11812657, 11228593, 10356419.

---

## Linha do tempo

### 2026-12-06

`PROMPT` (literal):
> leia rules.ms. crie um arquivo de memoria um arquivo para armazenar meus prompts e tudo mais,
> tudo deve ser registrado, cada decisão meotdológica e cada ação.
> faça esse trabalho, pesquise artigos sobre esse tipo de detecção e os melhores projetos, baixe
> uma base de dados real de diabeticos para usar como um extra, uma base grande, pesquise projetos
> perfeitros. use plsda e modelos uteis de ultima linha, quero os melhores resultados possiveis.
> pesquise muitos artigos relacionados a isso, faça analises e afins.

`AÇÃO` — Leitura de `rules.md` (página da competição + regras Kaggle). Contexto resumido acima.

`AÇÃO` — Inventário da pasta: existem apenas `rules.md`, `submission_template.csv` e
`28840-673-23457-1-10-20240610.pdf`. **Os CSVs de treino/teste não estão na pasta** nem foram
encontrados no disco G:, Desktop ou Documents. Não há `~/.kaggle/kaggle.json` (sem acesso à API).

`PENDÊNCIA` — Obter `kaggle-training set` e `kaggle-test` (download manual em "Download All" na aba
Data da competição, ou colocar `kaggle.json` em `C:\Users\diego\.kaggle\`).

`AÇÃO` — Criado este arquivo `REGISTRO.md` como memória do projeto.

`DECISÃO` — Ambiente: Python 3.12 via `uv` em `.venv/` (o Python 3.14 do sistema não tem pacotes de
ML e várias bibliotecas — PyTorch, CatBoost, TabPFN — ainda têm melhor suporte em 3.12).
Mesma versão funciona em Fedora/Ubuntu, atendendo ao requisito de entrega em Linux.

`AÇÃO` — `uv venv .venv --python 3.12`; instalação de numpy, pandas, scipy, scikit-learn, xgboost,
lightgbm, catboost, optuna, matplotlib, seaborn, pypdf, ucimlrepo, kaggle, tabpfn, torch, shap,
imbalanced-learn, joblib. Instalação concluída sem erros.

`AÇÃO` — Perguntei ao usuário como obter os dados; resposta: "Vou baixar e colocar na pasta".

`PROMPT` (literal):

> coloquei ja

`AÇÃO` — Zip `deteccao-de-diabetes-projeto-final-md.zip` (35 MB) extraído em `data/raw/`:
`train_spectra.csv` (624 espectros + header; colunas `id`, 3736 números de onda de 399,19 a
4000,6 cm⁻¹, `class`) e `test_spectra.csv` (364 espectros, sem `class`).

`DECISÃO` — Criado `.gitignore` excluindo `data/raw/` e `*.zip`: o repositório tem remote `origin`
e a base **não pode ser publicada** (regra da disciplina + licença CC BY-NC-ND).

`PESQUISA` — PDF da pasta = **Andrade, Sabino-Silva & Carneiro (SBCAS 2024)**, "Evolutionary Neural
Architecture Search for Type 2 Diabetes Mellitus Diagnosis from Salivary ATR-FTIR Spectroscopy"
(<https://sol.sbc.org.br/index.php/sbcas/article/download/28840/28645>). Pontos-chave:

- Dados reais de **saliva ATR-FTIR** coletados no HC-UFU: **68 sujeitos (23 não diabéticos,
  45 DM2 descontrolados)**, originalmente de Caixeta et al. 2023 (Diagnostics 13(8):1396).
- CNN 1D com 2 camadas conv + até 3 FC; arquitetura buscada por Algoritmo Genético
  (população 100, 50 gerações, fitness = AUC em CV 4-fold).
- Melhor resultado no teste (17 amostras): acurácia balanceada 0,83, **F1-macro 0,86**,
  recall DM 1,0, especificidade 0,67. SHAP: modos vibracionais de **proteínas** (amida I/II) dominam.
- Caixeta et al. 2023 (SVM + LDA): bandas **2962, 1641 e 1073 cm⁻¹** maiores em DM2;
  SVM: sensibilidade 93,3%, especificidade 74%, acurácia 87%.

`DECISÃO` — Hipótese de trabalho: a base da competição deriva desse projeto UFU (saliva ATR-FTIR).
624 espectros de treino >> 68 pacientes ⇒ provavelmente há **réplicas técnicas** por paciente e
**espectros sintéticos** (o enunciado confirma "reais e artificiais"). Consequência: validação
cruzada aleatória por espectro pode **vazar** (réplica/sintético do mesmo paciente em treino e
validação) e inflar métricas. Plano: investigar estrutura de grupos (similaridade entre espectros)
na EDA e, se houver grupos, usar **validação cruzada agrupada (GroupKFold)**.

`DECISÃO` — **O conjunto de teste fica fora de tudo** (nem EDA comparativa, nem validação
adversarial, nem pseudo-rótulo, nem ajuste de pré-processamento com estatísticas do teste).
Ele só é lido no passo final de predição. Motivo: regra explícita da competição.

`AÇÃO` — `src/data.py` (carregamento) e `src/eda.py` (EDA do treino). Figuras em `outputs/figures/`.

`RESULTADO` — EDA do treino:

- 624 espectros: **300 controle / 324 DM** (≈ balanceado — diferente dos 23/45 pacientes reais,
  indicando balanceamento por dados sintéticos). Sem NaN, sem duplicatas exatas.
- 3736 pontos, 399–4000 cm⁻¹, passo 0,964 cm⁻¹. Valores em ±0,03 com 44% negativos ⇒ os
  espectros **já vêm pré-processados, aparentando 1ª derivada** (amida I ~1650 e amida II ~1545
  aparecem como pares negativo/positivo).
- Ids 10000–11038 intercalados com os do template de teste ⇒ treino/teste são partição aleatória
  do mesmo conjunto.
- Diferença média DM − controle concentrada em **amida I/II (1700–1500 cm⁻¹)**, região
  1450–1380, CH alifático (2960–2850) e 1100–1000 — consistente com Caixeta et al. 2023.
- Correlação com vizinho mais próximo: mediana 0,990; 1-NN acerta a classe em 88,3%.
- Agrupamento hierárquico (1 − correlação): quase tudo singleton até limiar 0,005 ⇒ não há
  blocos óbvios de réplicas idênticas; no limiar 0,01 → 436 grupos (pureza 98,6%).

`AÇÃO` — `src/eda_noise.py`: ruído por espectro = desvio padrão do resíduo de um filtro SG
(janela 15, ordem 2) em regiões sem sinal biológico.

`RESULTADO` — **Achado crítico: o ruído é bimodal e quase determina a classe.**

- Região silenciosa 1900–2300 cm⁻¹: AUC(ruído → controle) = **0,868**; região 400–600: 0,857.
- Cluster de alto ruído (log10 > −3,8): **245 espectros = 238 controle / 7 DM**.
- Cluster de baixo ruído: **379 espectros = 62 controle / 317 DM**.
- Dentro do cluster de baixo ruído, 1-NN acerta 84,2% — praticamente igual à classe majoritária
  (83,6%). O sinal biológico "verdadeiro" é bem mais fraco do que a separação global sugere.

`DECISÃO` — Interpretação: há **dois regimes de aquisição/geração** (provavelmente reais vs
artificiais, ou lotes de equipamento). Isso é um **atalho (shortcut learning)**: modelos podem
aprender "ruído alto = controle" em vez de bioquímica. Como treino e teste vêm do mesmo sorteio,
o atalho tende a funcionar no leaderboard, mas **pode falhar no terceiro conjunto externo**.
Estratégia adotada — toda configuração é avaliada em duas frentes:

1. **CV geral** (F1-macro, recall por classe, precisão) — o que o leaderboard mede.
2. **CV no subgrupo de baixo ruído** (F1-macro e acurácia balanceada só nesses espectros) —
   mede se o modelo aprendeu sinal bioquímico, e não só o regime de ruído.

Pré-processamentos que atenuam o atalho entram no espaço de busca: suavização SG, restrição às
regiões biológicas (900–1800 e 2800–3050 cm⁻¹), normalização vetorial/SNV. O modelo final deve
ser bom nas duas frentes, não apenas na primeira.

`DECISÃO` — Validação: **StratifiedGroupKFold 5-fold × 3 repetições** no treino, com grupos de
agrupamento hierárquico por correlação (limiar 0,01) para impedir que espectros quase idênticos
(réplicas/derivados sintéticos do mesmo paciente) fiquem em treino e validação ao mesmo tempo.
Métrica principal: F1-macro (a do leaderboard).

`AÇÃO` — Pipeline de modelagem criado:

- `src/preprocess.py` — transformador `Spectral` **sem estado** (região espectral, suavização
  Savitzky–Golay, normalização L2/SNV, binning por média). Por não aprender nada dos dados, pode ser
  aplicado antes da CV sem vazamento. 4 variantes:
  `full_b4` (espectro inteiro, bin 4 → 934 pts), `full_sg_b4` (+ SG 15/2),
  `bio_sg_b2` (só 900–1800 + 2800–3050 cm⁻¹, SG 15/2, bin 2), `bio_sg_b2_l2` (+ norma L2).
- `src/models.py` — **PLS-DA** (PLSRegression sobre y∈{0,1}, limiar 0,5, `scale=False` para não
  inflar regiões de ruído; inclui VIP), PCA-LDA, regressão logística L2, SVM linear, SVM RBF, kNN
  (cosseno), Random Forest, Extra Trees, LightGBM, XGBoost, CatBoost, TabPFN. Hiperparâmetros
  principais (nº de componentes PLS, C, gamma, nº PCs, k) por **GridSearch interno 4-fold dentro de
  cada fold externo (nested CV)** com F1-macro.
- `src/cv.py` — StratifiedGroupKFold 5×3 + métricas: F1-macro, precisão macro e DM, recall DM,
  recall controle, AUC, e as mesmas no subgrupo de baixo ruído (`lowN_*`).
- `src/benchmark.py` — roda prep × modelo em paralelo e salva predições OOF em `outputs/oof/`.
- `src/cnn.py` — CNN 1D residual (4 blocos, pooling médio+máximo, AdamW, OneCycle, 120 épocas) com
  augmentation espectral (escala ±10%, deslocamento ±2 pts, ruído gaussiano) e opção de
  "transplante de ruído".

`RESULTADO` — Teste rápido (smoke): PLS-DA `full_b4` F1-macro **0,874**; logística 0,865. CNN com 2
épocas: F1 0,876 mas AUC no baixo ruído **0,59** — aprendeu só o atalho.

`RESULTADO` — Benchmark `full_b4` (CV agrupada 5×3; média das 3 repetições):

| modelo | F1-macro | recall DM | recall ctrl | AUC | F1 baixo-ruído | bal.acc baixo-ruído | AUC baixo-ruído |
|---|---|---|---|---|---|---|---|
| XGBoost | **0,914** | 0,952 | 0,873 | 0,970 | 0,706 | 0,677 | 0,873 |
| LightGBM | 0,912 | 0,958 | 0,864 | 0,972 | 0,684 | 0,653 | 0,878 |
| Extra Trees | 0,902 | 0,948 | 0,853 | 0,953 | 0,645 | 0,622 | 0,791 |
| Random Forest | 0,893 | 0,922 | 0,863 | 0,960 | 0,656 | 0,637 | 0,825 |
| SVM RBF | 0,888 | 0,940 | 0,833 | 0,946 | 0,757 | 0,742 | 0,870 |
| PLS-DA | 0,874 | 0,958 | 0,788 | 0,950 | 0,705 | 0,675 | 0,874 |
| SVM linear | 0,871 | 0,936 | 0,802 | 0,933 | **0,767** | **0,758** | 0,881 |
| Logística | 0,865 | 0,951 | 0,776 | 0,940 | 0,753 | 0,730 | **0,895** |
| PCA-LDA | 0,832 | 0,907 | 0,754 | 0,910 | 0,664 | 0,657 | 0,822 |
| kNN | 0,719 | 0,928 | 0,526 | 0,795 | 0,531 | 0,530 | 0,633 |

Leitura: árvores/boosting lideram no geral, mas são as piores dentro do baixo ruído ⇒ exploram
mais o atalho. Modelos lineares (SVM linear, logística) perdem ~4 pontos no geral e ganham ~8 no
subgrupo ⇒ capturam mais sinal bioquímico. AUC no baixo ruído ≈ 0,87–0,90 em vários modelos:
**há sinal real**; a acurácia balanceada baixa ali vem de limiar descalibrado para esse subgrupo
(84% DM).

`AÇÃO` — Erro: CatBoost quebrou em paralelo (`ModuleNotFoundError: _catboost` ao desserializar a
exceção do worker). Causa: todos os workers gravando em `catboost_info/`. Correção:
`allow_writing_files=False`. Também silenciados os FutureWarnings do sklearn nos workers.
Criado `src/summarize.py` (resume todos os OOF salvos em `outputs/leaderboard_cv.csv`).

`AÇÃO` — Criado `src/robust.py`: augmentation por **transplante de ruído** (resíduo de alta
frequência de espectros ruidosos do treino somado a cópias dos espectros limpos) e **testes de
estresse contrafactuais** na validação: (a) DM limpo + ruído transplantado → % ainda DM;
(b) controle ruidoso suavizado → % ainda controle. Mede dependência do atalho.

`DECISÃO` — **Base externa grande e real**: *CDC Diabetes Health Indicators* (UCI id 891, BRFSS
2015, CC BY 4.0), <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>.
Baixada com `src/external_download.py` → `data/external/cdc_diabetes_health_indicators.csv`:
**253.680 registros, 21 indicadores, 35.346 positivos (13,9%)**. Justificativa: é a maior base
pública real de diabetes com rótulo. **Limitação declarada:** é tabular (questionário), não
espectral ⇒ **não pode ser combinada aos espectros FTIR** para treino. Uso: estudo complementar com
a mesma metodologia (PLS-DA + boosting + TabPFN), para os slides/discussão. Alternativa espectral
avaliada: Raman de pele (Guevara et al. 2018, Kaggle `codina/raman-spectroscopy-of-diabetes`) —
modalidade mais próxima, mas pequena (~20 pacientes) e exige credencial Kaggle.

`AÇÃO` — Criado `src/external_study.py` (CDC: PLS-DA, logística, LightGBM, XGBoost, CatBoost,
TabPFN; CV estratificada 5-fold; limiar por F1-macro numa validação interna do fold de treino, pois a
base é desbalanceada).

`AÇÃO` — TabPFN: a versão instalada (pacote 10.3) baixa por padrão pesos ≥2.5, que exigem aceitar a
licença por login no navegador (falhou em modo não interativo). **Decisão:** usar
**TabPFN v2** (Hollmann et al., *Nature* 637:319–326, 2025), de pesos abertos e sem login, via
`TabPFNClassifier.create_default_for_version(ModelVersion.V2)`. Testado: funciona em CPU.

`DECISÃO` — **Regra de seleção do modelo final (fixada antes de ver os ensembles):**
`escore = 0,5 × F1-macro geral + 0,5 × acurácia balanceada no subgrupo de baixo ruído`.
Ensemble por média de probabilidades com seleção gulosa com reposição (Caruana et al., 2004) sobre
as OOF. Justificativa: o leaderboard mede o F1 geral, mas o terceiro conjunto externo pode não
ter o mesmo atalho; o escore pesa igualmente as duas frentes. Os testes de estresse servem de
verificação adicional.

`AÇÃO` — Benchmark completo (44 configurações; tabela integral em `outputs/leaderboard_cv.csv`).
Falha isolada: CatBoost em `bio_sg_b2_l2` (mesmo erro de desserialização em um fold). **Não
re-executado**: esse pré-processamento é inferior em todos os modelos (F1 0,65–0,85).

`RESULTADO` — Principais achados do benchmark (média de 3 repetições de CV agrupada 5-fold):

| prep | modelo | F1-macro | recall DM | recall ctrl | AUC | bal.acc baixo-ruído |
|---|---|---|---|---|---|---|
| full_b4 | XGBoost | **0,914** | 0,952 | 0,873 | 0,970 | 0,677 |
| full_b4 | CatBoost | 0,913 | 0,957 | 0,867 | 0,969 | 0,661 |
| full_b4 | LightGBM | 0,912 | 0,958 | 0,864 | 0,972 | 0,653 |
| full_b4 | SVM RBF | 0,888 | 0,940 | 0,833 | 0,946 | 0,742 |
| full_b4 | PLS-DA | 0,874 | 0,958 | 0,788 | 0,950 | 0,675 |
| full_b4 | SVM linear | 0,871 | 0,936 | 0,802 | 0,933 | 0,758 |
| bio_sg_b2 | **PLS-DA** | 0,865 | 0,916 | 0,812 | 0,935 | **0,761** |
| bio_sg_b2 | LightGBM | 0,834 | 0,900 | 0,766 | 0,904 | 0,647 |
| bio_sg_b2 | XGBoost | 0,817 | 0,893 | 0,740 | 0,903 | 0,643 |

Conclusões:

1. **Restringir às regiões biológicas derruba as árvores** (F1 0,91 → 0,81–0,83): parte grande do
   desempenho delas vinha de regiões sem bioquímica (silenciosas/bordas) ⇒ evidência direta do atalho.
2. **PLS-DA é o modelo mais estável**: perde só 0,9 ponto ao ficar só com as regiões biológicas e
   tem a melhor acurácia balanceada no subgrupo de baixo ruído (0,761). É o candidato "honesto".
3. Suavização SG (`full_sg_b4`) não muda nada relevante; normalização L2 piora tudo; kNN é fraco.
4. Variância entre repetições é baixa (dp do F1 ≤ 0,016) ⇒ ranking estável.

`AÇÃO` — Fase 2 disparada em segundo plano (`scripts/phase2.ps1`): robustez com/sem transplante de
ruído, CNN 1D (4 variantes), TabPFN v2, estudo externo CDC. Criados `run_all.sh` (pipeline Linux
completo), `requirements.txt` (versões fixadas), `src/train_final.py` (treino final + submissão; o
teste só é lido aqui) e `docs/REVISAO_LITERATURA.md` (revisão com ~30 referências).

`AÇÃO` — `src/interpret.py`: VIP do PLS-DA (treino completo, só para interpretação) →
`outputs/figures/plsda_vip.png`, `plsda_scores.png`, `outputs/plsda_top_vip.csv`.

`RESULTADO` — Interpretação do PLS-DA:

- `bio_sg_b2` (20 VL): top-VIP = **amida I (1620–1660 cm⁻¹)** e **amida II (~1555 cm⁻¹)**, além de
  ~1400 cm⁻¹ (COO⁻) e CH alifático (2850–2930). Coerente com o SHAP de Andrade et al. 2024
  (proteínas dominam) e com as bandas de Caixeta et al. 2023.
- `full_b4` (20 VL): o maior VIP é **400,6 cm⁻¹ (borda do detector)** e há VIP > 1 em
  **2000–2200 cm⁻¹ (região silenciosa)** ⇒ o modelo no espectro inteiro usa artefato de aquisição.
  VIP médio por região: 900–1800 = 1,08; 1800–2800 = 0,55; 400–900 = 0,74.

`RESULTADO` — Robustez (`outputs/robust_none.csv`, `outputs/robust_tp.csv`). `estresse DM` = % de
DM limpos que continuam DM após receberem ruído transplantado; `estresse C` = % de controles ruidosos
que continuam controle após suavização SG:

| prep | modelo | F1 | bal.acc baixo-ruído | estresse DM | estresse C |
|---|---|---|---|---|---|
| full_b4 | XGBoost | 0,913 | 0,674 | 0,839 | 0,996 |
| full_b4 | XGBoost + transplante | 0,908 | 0,649 | **0,944** | 0,977 |
| full_b4 | LightGBM | 0,911 | 0,652 | 0,851 | 0,999 |
| full_b4 | LightGBM + transplante | 0,910 | 0,630 | **0,951** | 0,994 |
| full_b4 | SVM RBF | 0,887 | 0,738 | 0,886 | 0,867 |
| full_b4 | SVM RBF + transplante | **0,895** | 0,713 | 0,919 | 0,923 |
| full_b4 | SVM linear + transplante | 0,869 | 0,767 | 0,928 | 0,866 |
| full_b4 | logística + transplante | 0,867 | 0,733 | 0,952 | 0,863 |
| bio_sg_b2 | PLS-DA | 0,865 | 0,761 | 0,878 | 0,901 |
| bio_sg_b2 | **PLS-DA + transplante** | 0,862 | **0,774** | **0,916** | **0,903** |

Conclusões:

1. **Transplante de ruído reduz a dependência do atalho** (estresse DM +5 a +11 pontos em todos os
   modelos) com custo ≤ 0,5 ponto de F1 geral; no SVM RBF o F1 **sobe** (0,887 → 0,895).
2. Árvores continuam fracas no subgrupo de baixo ruído mesmo com transplante (0,63–0,65).
3. **PLS-DA nas regiões biológicas + transplante = modelo mais equilibrado** (maior acurácia
   balanceada no baixo ruído e robustez mínima 0,903).
4. Limitação do teste `estresse C`: a suavização remove só o ruído de alta frequência, não as
   oscilações largas de 1900–2200 cm⁻¹ (provável artefato de CO₂/diamante do ATR). Por isso as árvores
   "passam" nele (0,99) sem serem robustas — o teste é assimétrico e deve ser lido com cautela.

`RESULTADO` — CNN 1D residual, `full_sg_b4`, 120 épocas, sem transplante: F1-macro **0,891**, recall
DM 0,931, recall controle 0,849, AUC 0,945, mas acurácia balanceada no baixo ruído **0,614** (AUC
0,750) ⇒ assim como as árvores, a CNN aprende principalmente o atalho. Custo: ~16 min por
configuração em CPU (15 folds, 8 processos).

`AÇÃO` — Problema de ferramenta: os logs gravados pelo PowerShell com `*>` saem em UTF-16 e o `grep`
do bash não os lê (pareciam vazios). Passei a ler os logs via `Get-Content`.

`AÇÃO` — `src/ensemble.py` ampliado com dois objetivos: `combined` (regra registrada) e `f1` (só
F1-macro geral, perfil "leaderboard", como referência). Prévia (antes de CNN/TabPFN):

| ensemble | membros | F1-macro | recall DM | recall ctrl | bal.acc baixo-ruído | AUC baixo-ruído |
|---|---|---|---|---|---|---|
| combined | SVM lin+tp ×2, PLS-DA bio+tp, PLS-DA bio | 0,886 | 0,954 | 0,814 | **0,786** | 0,916 |
| f1 | XGBoost ×3, SVM RBF+tp ×2, SVM lin+tp | **0,925** | 0,965 | 0,882 | 0,716 | 0,902 |

Ambos superam qualquer modelo isolado no seu próprio objetivo (melhor isolado: F1 0,9135; bal.acc
0,774). Ressalva: a seleção usa as mesmas OOF que a avaliam ⇒ leve otimismo.

`AÇÃO` — `src/figures.py`: gráfico F1 geral × acurácia balanceada no baixo ruído
(`outputs/figures/tradeoff_f1_vs_robustez.png`). Paleta categórica validada com o validador de
paletas (4 cores: passa CVD e visão normal; contraste < 3:1 em 3 cores ⇒ identidade reforçada por
forma do marcador, rótulos diretos e legenda).

`RESULTADO` — CNN 1D com transplante de ruído (`full_sg_b4`, resíduos no espaço pré-processado):
F1-macro 0,877, recall DM 0,902, recall controle 0,850, AUC 0,934, bal.acc baixo-ruído **0,612**
(AUC 0,722). O transplante **não** ajudou a CNN.

`DECISÃO` — **Interrompidas as variantes de CNN nas regiões biológicas** (`bio_sg_b2`, com e sem
transplante) após ~10 min, sem resultado salvo. Motivo: cada configuração custa ~16 min em CPU e as
duas CNNs já avaliadas ficaram atrás de SVM/PLS-DA/boosting no F1 geral e foram as piores no
subgrupo de baixo ruído. Com 624 espectros, a CNN não tem vantagem — de acordo com Krohling et al.
2023 (alerta para poucas amostras) e com o próprio artigo SBCAS 2024 (F1 0,86 com 68 sujeitos).
O tempo foi realocado para TabPFN v2 e para o estudo externo. `run_all.sh` atualizado para rodar só
as duas variantes de CNN avaliadas.

### 2026-12-06 (continuação)

`PROMPT` (literal):

> continue

`AÇÃO` — Retomada após troca de modelo do assistente (comando `/model opus`, feito pelo usuário).
Situação no momento: TabPFN v2 concluído nos dois pré-processamentos; ensembles reavaliados;
estudo externo CDC executado parcialmente (TabPFN falhou, ver abaixo).

`AÇÃO` — Estudo externo CDC: o TabPFN falhou com "Running on CPU with more than 1000 samples is not
allowed". Correção em `src/external_study.py`: `ignore_pretraining_limits=True`; o script passou a
aceitar a lista de modelos por argumento e a mesclar resultados em `outputs/external/cdc_results.csv`
(o CSV foi reconstruído a partir do log dos 5 modelos já concluídos). TabPFN relançado sozinho em
segundo plano. Observação operacional: um lançamento anterior com `&` não tinha morrido e havia duas
cópias idênticas rodando; encerrei uma para não disputar CPU.

`RESULTADO` — CDC Diabetes Health Indicators (BRFSS 2015, 253.680 pessoas, 21 variáveis, 13,9%
positivos), CV estratificada 5-fold, limiar escolhido por F1-macro numa validação interna de 20%:

| modelo | F1-macro | precisão macro | recall DM | recall ctrl | AUC | limiar |
|---|---|---|---|---|---|---|
| PLS-DA (8 comp.) | 0,670 | 0,655 | 0,514 | 0,872 | 0,819 | 0,27 |
| Logística | 0,673 | 0,658 | 0,523 | 0,872 | 0,822 | 0,25 |
| LightGBM | 0,680 | 0,666 | 0,524 | 0,879 | 0,829 | 0,28 |
| XGBoost | 0,680 | 0,666 | 0,523 | 0,880 | 0,829 | 0,28 |
| CatBoost | 0,681 | 0,669 | 0,512 | 0,885 | 0,830 | 0,28 |

AUC 0,82–0,83, a mesma faixa da literatura nessa base. Boosting ganha só ~1 ponto de F1 sobre a
logística: em dados tabulares de questionário, o teto é dado pela informação disponível, não pelo
modelo. A base não é misturada com o FTIR (outra população e outra modalidade).

`AÇÃO` — `src/train_final.py`: membros repetidos no ensemble (seleção com reposição) passaram a ser
treinados uma só vez (`dict.fromkeys`), mantendo o peso na média. Treino final executado duas vezes;
é a **primeira e única leitura do teste**:

- `--key combined --out submission.csv` → ensemble robusto (regra registrada), 364 linhas, 51,4%
  preditos diabetes;
- `--key f1 --out submission_f1.csv` → ensemble de máximo F1, 53,6% preditos diabetes.

Validação dos arquivos: ids idênticos ao modelo de submissão, classes {0, 1} inteiras. Concordância
entre as duas submissões: 95,1% (18 de 364 diferem). Probabilidades salvas em
`outputs/test_probabilities_*.csv`.

`RESULTADO` — Ensembles finais (OOF da CV agrupada; levemente otimistas porque a seleção usa as
mesmas OOF):

| ensemble | membros | F1-macro | precisão macro | recall DM | recall ctrl | AUC | bal.acc baixo-ruído | AUC baixo-ruído |
|---|---|---|---|---|---|---|---|---|
| combined (padrão) | SVM lin+tp ×2, PLS-DA bio+tp, PLS-DA bio | 0,886 | 0,895 | 0,954 | 0,814 | 0,958 | **0,786** | 0,916 |
| f1 | XGBoost ×2, SVM RBF+tp, SVM RBF | **0,922** | 0,926 | 0,963 | 0,879 | 0,974 | 0,704 | 0,895 |

Com CNN e TabPFN no conjunto candidato, nenhum dos dois entrou nos ensembles.

`DECISÃO` — Submissão padrão: `submissions/submission.csv` (ensemble robusto), por ser a escolha da
regra fixada antes de ver os resultados e por depender menos do atalho de ruído, o que importa para o
terceiro conjunto (externo). Recomendação: marcar também `submission_f1.csv` como segunda seleção
final no Kaggle, porque ela tende a pontuar mais se o teste tiver o mesmo atalho do treino.

`AÇÃO` — Figura `tradeoff_f1_vs_robustez.png` refeita com os ensembles finais; rótulos ajustados
(CNN sobrepostos; rótulo do SVM RBF + transplante estava ao lado do ponto errado).

`AÇÃO` — README: seção "Resultados" preenchida com a tabela principal, os dois ensembles e a
recomendação de submissão.

`AÇÃO` — Slides (artefato privado do usuário, tipo "deck"): adicionados "Trade-off" e "Entrega".
Nenhum dado da competição foi enviado; só figuras agregadas e números de métricas.

`RESULTADO` — TabPFN v2 no CDC (treino subamostrado para 5.000, teste de cada fold subamostrado para
10.000, 2 folds; 724 s): F1-macro 0,661, precisão macro 0,671, recall DM 0,458, recall ctrl 0,891,
AUC 0,821. Fica atrás do boosting, que usa a base inteira; a limitação é de custo em CPU, não do
método. Importância por ganho no LightGBM (base inteira): HighBP, GenHlth, BMI, Age, HighChol,
Income, PhysHlth, MentHlth — coerente com a literatura de fatores de risco.

`AÇÃO` — README: seção "Base externa" com a tabela dos 6 modelos e as variáveis mais importantes.
Slides: adicionados "Base externa" e "Conclusões"; o deck está completo (15 slides).

`PENDÊNCIA` — Para o aluno: (1) trocar "[Seu nome]" na capa dos slides; (2) enviar
`submissions/submission.csv` (padrão) e `submissions/submission_f1.csv` no Kaggle e marcar as duas
como seleções finais; (3) revisar e ajustar os slides, que a regra da disciplina atribui ao aluno;
(4) nenhum commit foi feito — `data/raw/` e `*.zip` estão no `.gitignore`, os dados não podem ser
publicados.

### 2026-12-06 (meta de desempenho)

`PROMPT` (literal):

> ainda está ruim, quero pelo menos 0.96447, é o piso do f1 macro. é o minimo

`DECISÃO` — Nova meta: F1-macro ≥ 0,96447 (piso definido pelo usuário). O critério de escolha passa a
priorizar o F1-macro do leaderboard; a robustez ao atalho vira informação secundária. A regra do
teste continua: o teste não é usado em treino nem em validação.

`PROMPT` (literal, enviado durante o trabalho):

> lembre-se que ele será avaliado no kaggle de forma privada e aquele que deve considerar o piso

`DECISÃO` — O piso de 0,96447 vale para o **leaderboard privado**. Consequências: (1) nenhuma escolha
é feita pela nota pública (evita sobreajuste ao público, que costuma derrubar a privada); (2) a
seleção usa só validação no treino, com muitas repetições, buscando média alta **e** baixa variância;
(3) a estimativa principal passa a ser a CV estratificada de 10 dobras, cujo treino (90%) se parece
mais com o modelo final (100% do treino).

`PESQUISA` (só treino) — Sondagem da estrutura dos dados (`src/probe_structure.py` e scripts de
sondagem):

- H1 refutada: os ruidosos **não** são cópias ruidosas dos limpos (o vizinho limpo mais parecido de
  um ruidoso é da mesma classe só em 24–33% dos casos). Os ruidosos formam famílias quase idênticas
  entre si (correlação ≈ 0,9999 após suavização); 117 dos 238 controles ruidosos ficam sobre o
  segmento entre dois outros espectros (assinatura de interpolação).
- Os limpos não são interpolações (resíduo de segmento alto); o id não vaza a classe (AUC 0,53).
- Erros do ensemble de máx. F1: 0 nos ruidosos; 35 dos 62 controles limpos e 11 dos 317 DM limpos.
  **Todo o ganho possível está nos limpos.**
- Dentro dos limpos, regiões sem bioquímica separam as classes melhor que as bandas biológicas
  (1-NN: 0,83 de acurácia balanceada em 3050–4000 cm⁻¹ contra 0,78 nas bandas biológicas), e o
  resíduo de alta frequência X − SG(X, 7) sozinho dá AUC 0,96 com SVM RBF. Nenhuma estatística simples
  (desvio, autocorrelação, curtose por região) passa de 0,75: é um padrão por número de onda,
  compatível com compensação atmosférica (vapor d'água/CO₂) diferente entre sessões de aquisição.
  Interpretação: impressão digital de sessão, outro atalho de aquisição — mas o teste é uma partição
  aleatória do mesmo conjunto, então ele vale também no teste.
- Especialistas nos limpos (CV estratificada só dos limpos, 10 repetições, AUC): SVM RBF no resíduo
  hp7 0,960; SVM nas regiões não biológicas 0,957; SVM espectro inteiro 0,950; logística 0,938;
  PCA+SVM 0,951; MLP 0,931; Extra Trees 0,923; QDA 0,914; TabPFN v2 0,904 (16 min); kNN ≤ 0,89;
  SVM nas bandas biológicas 0,877. Incluir os ruidosos no treino do especialista piora (0,958 → 0,941).
- Curva de aprendizado (SVM hp7, limpos): AUC 0,949 (66% de treino) → 0,955 (80%) → 0,962 (90%).

`AÇÃO` — Novo modelo `src/twostage.py` (TwoStage): porteiro fixo de ruído (log10 < −3,8) →
ruidosos vão para um modelo global (XGBoost, espectro inteiro), limpos para especialistas SVM
calibrados (sigmoide, `ensemble=False`). `src/preprocess.py` ganhou `NONBIO_REGIONS` e a opção
`hp` (resíduo de alta frequência). Nova avaliação `src/lb_proxy.py` com CV estratificada simples
(`cv.splits_random`, estratos = classe × regime de ruído).

`RESULTADO` — CV aleatória 5×3 (proxy do leaderboard), limiar 0,5:

| modelo | F1-macro | erros (de 624) | erros limpos | erros ruidosos |
|---|---|---|---|---|
| XGBoost global (referência) | 0,925 | 46,3 | 45,3 | 1,0 |
| SVM RBF global | 0,933 | 42,0 | 39,7 | 2,3 |
| TwoStage: SVM não-bio | 0,952 | 30,0 | 29,0 | 1,0 |
| TwoStage: SVM hp7 | 0,963 | 23,3 | 22,7 | 0,7 |
| TwoStage: SVM não-bio + hp7 | **0,963** | 23,0 | 22,3 | 0,7 |

Variância de partição é grande com 62 controles limpos (a mesma configuração vai de AUC 0,944 a
0,958 conforme a semente), por isso as comparações finais usam mais repetições.

`AÇÃO` — Calibração do especialista trocada de `CalibratedClassifierCV(ensemble=True)` (5 SVMs com
80% dos dados cada) para `ensemble=False` (um SVM com todos os dados, calibrado por CV): AUC nos limpos
sobe e F1 0,949 → 0,952. Diagnóstico de diferença de AUC entre triagem e pipeline: era variância de
partição (mesma configuração: 0,944 com uma semente, 0,958 com outra).

`PESQUISA` (só treino) — Variantes do especialista de textura (limpos, 10 dobras × 10 repetições):
média de escores de SVMs em visões diferentes supera a concatenação; peso de classe é irrelevante.
AUC nos limpos: hp7 0,964; não-bio + hp7 + hp31 0,970; não-bio + hp7 + hp7d1 0,9715;
não-bio + hp7 + hp31 + hp7d1 0,9715. Ablação por região do resíduo hp7: informação espalhada, mais forte
em 1300–1800, 1800–2300 e 3600–4000 cm⁻¹ (faixas de linhas de vapor d'água). Estatísticas simples da
textura (desvio, autocorrelação, curtose) não passam de AUC 0,75. Escalas alternativas (robusta, PCA
branqueado, sem padronização, SNV antes do filtro) pioram. TabPFN v2 nos limpos: 0,904.

`PESQUISA` — Erros persistentes: 16 espectros erram em todas as repetições (12 controles limpos com
p(DM) 0,57–0,99; 3 DM limpos; 1 DM ruidoso). Dois deles estão num grupo de espectros quase idênticos
(correlação > 0,99) com rótulos [0, 1, 1, 1, 0]: praticamente inseparáveis pelo espectro. O PLS-DA nas
regiões biológicas acerta 7 dos 16, mas com p ≈ 0,5 e errando muitos outros; misturas com ele ou com o
SVM global ganham no máximo 1 erro (dentro do ruído) e **não foram adotadas**, para não sobreajustar.
O porteiro de ruído está correto: há uma faixa vazia entre −4,0 e −3,8 e os ruidosos ficam em −3,7 a −3,3.

`RESULTADO` — CV estratificada 10 dobras (proxy do leaderboard, treino 90%):

| modelo | repetições | F1-macro | erros (624) | erros limpos | erros ruidosos | recall DM | recall ctrl |
|---|---|---|---|---|---|---|---|
| XGBoost global | 3 | 0,927 | 45,7 | 44,3 | 1,3 | 0,958 | 0,893 |
| SVM RBF global | 3 | 0,944 | 35,0 | 31,7 | 3,3 | 0,942 | 0,946 |
| PLS-DA bio global | 3 | 0,911 | 55,3 | 46,0 | 9,3 | 0,926 | 0,896 |
| TS não-bio + hp7 + hp31 | 6 | **0,9663 ± 0,0035** | 21,0 | 19,8 | 1,2 | 0,977 | 0,955 |
| TS não-bio + hp7 + hp31 + hp7d1 | 6 | 0,9649 ± 0,0027 | 21,8 | 20,7 | 1,2 | 0,974 | 0,955 |
| TS não-bio + hp7 + hp7d1 | 6 | 0,9636 ± 0,0034 | 22,7 | 21,5 | 1,2 | 0,973 | 0,954 |

CV agrupada 5×3 do vencedor: F1 0,938 (recall DM 0,975, ctrl 0,899) — acima do melhor modelo da 1ª
fase na mesma CV (0,922); o ganho não depende só de quase-duplicatas.

`DECISÃO` — Regra: maior F1 médio na CV 10×6. Modelo final = TwoStage `svm_nonbio+svm_hp7+svm_hp31`
(limpos) + XGBoost `full_b4` (ruidosos), limiar 0,5 sobre probabilidades calibradas. Segunda seleção
para o Kaggle: a variante de 4 visões (maior AUC nos limpos), para diversificar as duas seleções
finais (a nota privada usa a melhor das duas). Registradas em `outputs/final_selection.json`.

`AÇÃO` — `src/train_final.py` aceita membros `ts:<especialistas>:<global>`. Treino final (leitura única
do teste): `submissions/submission_lb.csv` (53,3% preditos DM) e `submissions/submission_lb2.csv`
(53,6%); ambos com ids idênticos ao modelo e classes {0, 1}. Concordância lb × lb2: 98,6% (5
diferem); lb × submissão f1 antiga: 96,4%; lb × robusta antiga: 94,8%. 18 espectros do teste têm
p(DM) entre 0,35 e 0,65.

`DECISÃO` — Avaliação honesta da meta: F1 esperado ≈ 0,966 (CV 10×6), pouco acima do piso de 0,96447.
Não há garantia: com ~200–250 espectros no privado, o desvio-padrão amostral do F1 é ≈ 0,01. A favor:
o modelo final usa 100% do treino e a curva de aprendizado ainda sobe. Ressalva registrada: o sinal
dos limpos é sobretudo de aquisição (impressão digital de sessão), válido no teste por ser do mesmo
conjunto; para dados externos, o ensemble robusto da 1ª fase segue mais confiável.

`AÇÃO` — `run_all.sh` passa a rodar `probe_structure.py`, `lb_proxy.py` (10×6 e agrupada) e gerar
`submission_lb.csv`/`submission_lb2.csv` (o `--quick` também). README atualizado (metodologia item 6,
estrutura, execução, resultados e recomendação de submissão).

`AÇÃO` — Slides: novo slide "Textura" (2ª fase) após "Trade-off"; "Entrega" refeito com as duas seleções
de dois estágios; "Conclusões" com o card 4 trocado por "Textura decide" e a limitação de que o sinal
da 2ª fase é de aquisição. Deck com 16 slides.

### 2026-12-06 (placar público da 2ª fase)

`PROMPT` (literal):

> ainda está fraco
>
> Submission and Description / Public Score / Select
> submission_lb2.csv — Complete · 17s to go — 0.95654
> submission_lb.csv — Complete · now — 0.95261
>
> tente novamente

`RESULTADO` — Placar **público** informado pelo usuário: `submission_lb2.csv` 0,95654;
`submission_lb.csv` 0,95261 (CV 10×6 previa ≈ 0,965–0,966). Ambos abaixo do piso de 0,96447.

`DECISÃO` — O placar público é só uma parte do teste (desvio amostral ≈ 0,01–0,015) e o piso vale para
o privado: ele **não** será usado para escolher modelos (evita sobreajuste ao público). Ele é tratado
como um sinal de que a estimativa pode estar otimista e de que é preciso ganho real na validação.

`PESQUISA` (só treino) — Novas hipóteses após o placar público:

- Parentesco por textura (espectros artificiais herdando o ruído do "pai"): **refutada**. Os resíduos
  de alta frequência dos limpos são muito correlacionados entre si (correlação máxima mediana 0,91):
  não são ruído aleatório, e sim linhas espectrais finas comuns (vapor d'água/CO₂) com amplitudes que
  variam; o vizinho por resíduo acerta a classe só em 86% (base 84%).
- PCA do resíduo hp7: 1ª componente explica 36% (AUC univariada 0,70); SVM sobre 20–40 componentes
  chega a 0,953, abaixo do SVM no resíduo completo (0,964). Não adotado.
- Precisão numérica do CSV (possível marca de espectro artificial): todos os valores têm precisão
  float64 completa; diferenças na contagem de notação científica só refletem a amplitude. Sem vazamento.
- Seleção gulosa de visões (SVM RBF, C=10, gamma ∈ {0,5; 1; 2}/n_features) sobre 18 visões (cru/hp5/hp7/
  hp11/hp31/hp7d1 × regiões inteira/não-bio/vapor/impressão digital/alta) nos limpos: AUC 0,9715 → 0,982
  (repetições não usadas na seleção: 0,982). Visões escolhidas: hp7d1 nas faixas de vapor (1300–2300 e
  > 3500 cm⁻¹), hp31 na impressão digital (900–1800), hp7d1 e hp31 nas não-bio, cru não-bio.
  Com semente nova a AUC fica em 0,979 (e 0,977 nas dobras do pipeline): ganho real, porém menor.

`AÇÃO` — `src/twostage.py`: especialistas parametrizados `"<visão>@<gamma>"` (`VIEWS`, `VAP_REGIONS`) e
fusão opcional por escores padronizados com calibração única (`fusion="z"`, especificação `tsz:` em
`lb_proxy.py`/`train_final.py`).

`RESULTADO` — CV estratificada 10×6 (proxy do leaderboard):

| modelo | F1-macro | erros (624) | erros limpos | recall DM | recall ctrl |
|---|---|---|---|---|---|
| TS 3 visões (submissão lb) | 0,9663 ± 0,0035 | 21,0 | 19,8 | 0,977 | 0,955 |
| TS 4 visões novas (média de prob.) | 0,9681 ± 0,0034 | 19,8 | 18,7 | 0,981 | 0,954 |
| TS 7 visões novas (média de prob.) | **0,9687 ± 0,0029** | 19,5 | 18,3 | 0,979 | 0,957 |
| TS 7 visões, fusão z | 0,9663 | 21,0 | — | — | — |

A fusão por escores não superou a média de probabilidades calibradas. O limiar 0,5 continua ótimo.

`AÇÃO` — Biblioteca ampliada em execução: 35 visões (cru, derivada, hp7/15/31/61, hp7d1, hp31d1 ×
5 regiões) × 6 modelos (SVM RBF com 3 gammas, logística, PLS-DA 10 e 20 componentes), com seleção
gulosa numa semente (1001) e validação em outra (2002).

`RESULTADO` — Biblioteca ampliada (40 visões × 6 modelos = 240 configurações, 8 min). Melhores isoladas
(AUC nos limpos, semente de seleção / validação): hp61 não-bio SVM 0,970/0,970; hp7d1 vapor SVM
0,970/0,971; hp61 inteiro 0,968/0,970. Melhor por família na validação: SVM 0,971; logística 0,955;
PLS-DA 0,90. Seleção gulosa (semente 1001) com validação na semente 2002: passo 3 (hp61 não-bio + hp31
impressão digital + hp7d1 vapor) 0,982/0,982; passo 8 0,984/0,9835 (+ PLS-DA 20 no hp61 da impressão
digital e hp7d1 não-bio com gamma 2). A validação acompanha a seleção: ganho real nos limpos.

`PESQUISA` — Hipótese de "pais no teste" (controles ruidosos artificiais gerados de controles reais,
cujos pais poderiam ter caído no teste): **refutada** no treino. A semelhança máxima de um limpo com os
ruidosos (suavização SG 31/61/101; regiões inteira, biológica, impressão digital, amidas) não distingue
controle de DM (AUC 0,41–0,59).

`AÇÃO` — `twostage.py`: visões lidas do nome (`view_kwargs`, `REGION_SETS`), modelos "@g" (SVM),
"@lr", "@plsK"; especialistas repetidos são treinados uma vez e a repetição vira peso. Novo
`src/expert_library.py` reproduz a busca (saídas `outputs/expert_library.csv` e
`outputs/expert_library_selection.json`).

`RESULTADO` — CV estratificada 10×6 (mesmas dobras):

| modelo | especialistas nos limpos | F1-macro | erros (624) | recall DM | recall ctrl |
|---|---|---|---|---|---|
| lb | não-bio, hp7, hp31 não-bio | 0,9663 ± 0,0035 | 21,0 | 0,977 | 0,955 |
| v3b (E7) | 7 visões da 1ª seleção gulosa | 0,9687 ± 0,0029 | 19,5 | 0,979 | 0,957 |
| v3c (L3) | hp61 não-bio, hp31 impressão digital, hp7d1 vapor | 0,9689 ± 0,0027 | 19,3 | 0,979 | 0,958 |
| **v3 (L8)** | L3 com pesos + PLS-DA 20 (hp61 imp. digital) + hp7d1 não-bio (g=2) | **0,9692 ± 0,0035** | **19,2** | 0,982 | 0,956 |

Comparação pareada com o lb (erros por repetição): v3 [−1, −4, 0, −3, 0, −3], nunca pior;
v3c [0, −5, −2, −1, −1, −1]. CV agrupada 5×3 do v3: 0,9376 (lb: 0,9382) — empate; o ganho aparece na
partição aleatória, que é a do leaderboard.

`DECISÃO` — Pela regra (maior F1 médio na CV 10×6): **principal = v3**; segunda seleção = **v3c** (quase
o mesmo F1, mais simples, difere do v3 em 4 espectros do teste). O v3b dá previsões idênticas ao v3 no
teste e foi descartado (arquivo removido).

`AÇÃO` — Treino final (leitura única do teste): `submissions/submission_v3.csv` e
`submissions/submission_v3c.csv` (ambos 53,3% preditos DM; ids e classes validados). Diferenças no
teste: v3 × lb 4, v3 × lb2 5, v3c × lb 6, v3 × v3c 4.

`DECISÃO` — Avaliação honesta: F1 esperado ≈ 0,969 (erro ≈ 3,1%); no privado (~250 espectros) o desvio
amostral é ≈ 0,011, logo a chance de ficar ≥ 0,96447 é da ordem de 2 em 3 — não há garantia. Os
placares públicos de lb/lb2 (0,953/0,957) são compatíveis com essa oscilação. O teto vem de ~12
controles limpos que todas as visões classificam como DM (alguns em grupos quase idênticos com rótulos
mistos). Técnicas que exigiriam usar o teste (pseudo-rótulos, transdução) estão vetadas pela regra.

`AÇÃO` — `run_all.sh` (etapa 6c roda `expert_library.py` e as validações dos finalistas; etapa 7 gera
v3, v3c, lb, lb2 e, se houver, os ensembles da 1ª fase) e README (metodologia item 6, tabela final,
recomendação, margem) atualizados.

`RESULTADO` — `src/expert_library.py` executado a partir do repositório reproduz exatamente a seleção
da sondagem (passos 1–8 idênticos, mesmas AUCs). Saídas em `outputs/expert_library.csv`,
`outputs/expert_library_selection.json` e `outputs/expert_library.log`. Slides "Textura" e "Entrega"
atualizados com o v3.

### 2026-12-06 (3ª rodada: busca do piso)

`PROMPT` (literal):

> [colado pelo usuário: o resumo da rodada anterior — v3 com F1 0,969 na CV 10×6, 19,2 erros em 624,
> chance estimada de ~2 em 3 de passar o piso, recomendação de enviar v3 e v3c]
>
> mas teste mais modelos, baixe modelos bons, pesquise, alguém já deve ter feito isso e dito como
> funciona sla, da um jeito. quero o piso

`DECISÃO` — Plano da 3ª rodada, com as mesmas regras (teste fora de qualquer treino/validação; nada
escolhido pelo placar público): (1) pesquisa — os três papers IEEE indicados pelo professor, a origem
da base (saliva ATR-FTIR, UFU) e como os espectros artificiais foram gerados, edições anteriores da
competição e repositórios públicos de alunos; métodos de ponta para espectros com poucas amostras;
(2) famílias de modelos ainda não testadas nos espectros limpos (onde estão todos os erros):
ROCKET/MiniRocket/MultiRocket/HYDRA, modelos de fundação para séries temporais e tabulares de licença
aberta, wavelets, processos gaussianos, empilhamento; (3) escolha das duas seleções finais pela
probabilidade estimada de pelo menos uma passar o piso (bootstrap sobre as OOF do treino). Restrição
das regras Kaggle (6c): só código/pesos com licença OSI que não limite uso comercial — exclui, por
exemplo, os pesos não comerciais do TabPFN 2.5.

`PESQUISA` — Origem provável da base: **Sanchez-Brito et al. 2022**, "Attenuated total reflection FTIR
dataset for identification of type 2 diabetes using saliva" (Comput. Struct. Biotechnol. J. 20:4542–4548,
doi:10.1016/j.csbj.2022.08.038; dados públicos no Figshare, doi:10.6084/m9.figshare.19450916). Saliva
seca em ATR, Jasco FTIR-6600, 120 varreduras, resolução 4 cm⁻¹, 399–4000 cm⁻¹, **3736 pontos** (igual
à nossa base), **1040 espectros = 500 controles + 540 DM2, um espectro por pessoa**, coleta de 10–15
amostras/dia entre fev/2019 e fev/2020, compensação de H₂O/CO₂ e linha de base no software do
equipamento. A proporção do nosso treino é idêntica (300/324 = 500/540) e 624 + 364 = 988 = 95% de
1040. Trabalhos do mesmo grupo: Sanchez-Brito et al., Talanta 2021 (ANN/SVM). Grupo da UFU: Caixeta
et al. 2023 (SVM, 68 sujeitos, outra coorte), Andrade et al. SBCAS 2024 (CNN por busca evolutiva),
representações por redes complexas (grafos de visibilidade). Repositórios de edições anteriores da
disciplina (gustavoog6/deteccao-diabetes, IgorOliveiraH/kaggle-diabetes-detection) usam dados
tabulares, não espectros.

`DECISÃO` — **A base pública não será baixada nem usada.** Se a nossa base deriva dela, os espectros
reais do teste estão lá com rótulo; treinar com ela (ou consultá-la) seria usar o teste no treino, o que
a regra proíbe, além de configurar rotulagem externa do teste (regra Kaggle 4b). Do artigo usamos só
conhecimento de domínio: um espectro por pessoa (não há réplicas reais; quase-duplicatas vêm dos
artificiais) e coleta em sessões diárias ao longo de um ano (explica a "impressão digital de sessão" no
vapor d'água).

`RESULTADO` — A base fornecida é a **1ª derivada da absorbância**: a soma acumulada do espectro médio
reconstrói amida I (1650), amida II (1545), CH (2930) e OH (3300), voltando à linha de base entre as
bandas. Não há normalização escondida (a intensidade integrada varia de 0,13 a 0,93; o ruído não depende
dela). Novas visões no domínio de absorbância (integral por região com linha de base linear; SNV,
amida I, área; razões de áreas de 15 bandas) × SVM/logística/PLS-DA (330 configurações, protocolo da
biblioteca): sozinhas chegam a AUC 0,92 nos limpos e somadas ao v3 não mudam nada (0,9835 → ≤ 0,9846
na validação, dentro do ruído). A bioquímica "limpa" não resolve os controles difíceis.

`RESULTADO` — **Tamanho do placar público.** Enumerando matrizes de confusão: as notas 0,95261 (lb) e
0,95654 (lb2) só são compatíveis entre si com **254 espectros** no público (lb: 12 erros; lb2: 11). E o
piso **0,96447 só é atingível exatamente com n = 254 (9 erros)**: é uma nota do placar público. Logo o
público tem 70% do teste (254) e o **privado, 30% (110 espectros)**. No privado, 3 erros dão F1 ≈ 0,9727
e 4 erros dão ≈ 0,9636 (< 0,96447): **o piso exige no máximo 3 erros em 110**. Com a taxa de erro da CV
(≈ 3,1%) espera-se ≈ 3,4 erros; com a do público (≈ 4,5%), ≈ 5. Isso não é usado para escolher modelo
(nada é ajustado pelo placar); serve para dimensionar o risco e orientar a escolha das duas seleções.

`AÇÃO` — Banco de testes nos limpos com o mesmo protocolo da biblioteca (10 dobras × 4 repetições,
sementes 1001/2002, escores fora da dobra padronizados), rodando também a biblioteca antiga para salvar
os escores e permitir seleção conjunta. Ambiente separado (scratchpad) para o `aeon` (MiniRocket), que
exigiria rebaixar numpy/pandas/scipy do projeto, e para o TabICL (BSD-3, pesos do Hugging Face).

`RESULTADO` — Famílias novas (AUC nos limpos, semente de seleção / validação; v3 = 0,9840 / 0,9835):

| família | melhor configuração | AUC | ganho somado ao v3 (validação) |
|---|---|---|---|
| absorbância integrada (330 configs) | 900–3800 cm⁻¹ sem normalização, SVM | 0,915 / 0,920 | ≤ +0,001 |
| posição/largura/assimetria de 13 bandas (cruzamento de zero da derivada) | SVM | 0,900 / 0,898 | +0,0015 |
| resíduo normalizado por espectro (L2/SNV) | hp61 não-bio, SVM | 0,969 / 0,969 | +0,001 |
| SVM com C ∈ {1, 3, 30, 100} | igual a C = 10 | 0,970 / 0,971 | 0 |
| kernel laplaciano | hp7d1 não-bio | 0,969 / 0,969 | 0 |
| média de kernels RBF (MKL) das 4 visões do v3 | C = 10, γ = 1 | 0,977 / 0,978 | — |
| MKL uniforme sobre famílias inteiras de visões | 18 visões de resíduo | 0,971 / 0,972 | — |
| logística C 0,1–1 e L1 | — | ≤ 0,95 | 0 |
| kNN cosseno no resíduo | — | ≤ 0,90 | 0 |
| MiniRocket (10 mil kernels) + ridge/logística | hp61 não-bio | 0,917 / 0,915 | 0 |

MiniRocket perde porque resume cada filtro pelo espectro inteiro (proporção de valores positivos), o
que apaga a posição das linhas de vapor — e a classe está justamente na posição.

`PESQUISA` — **Viés de seleção da biblioteca.** A seleção gulosa sobre o conjunto ampliado (812
candidatos) chegou a 0,9877 / 0,9887, mas seleção e validação usam as mesmas 379 amostras (só mudam as
dobras). Teste correto: escolher numa metade estratificada A e avaliar na metade B, que não influiu
(20–30 partições). Resultados em B: guloso na biblioteca antiga (procedimento do v3) 0,972; guloso no
conjunto ampliado 0,974 (+0,0014 ± 0,0015, empate); média uniforme de 72 SVMs de resíduo **sem seleção**
0,9735; **guloso + uniforme (média meio a meio) 0,9748: +0,0031 ± 0,0007 sobre o guloso, melhor em
77% das partições**. Conclusões: (1) a AUC de 0,984 do v3 é otimista em ~0,01 (o que é coerente com o
placar público pior que a CV); (2) ampliar a busca não ajuda; (3) "encolher" o ensemble escolhido em
direção a uma família inteira sem seleção generaliza melhor.

`DECISÃO` — Novo candidato **v4** = média, com peso igual, de dois grupos: os 8 especialistas do v3 e
a família uniforme `unif72` (SVM RBF calibrado em 6 resíduos — hp7, hp15, hp31, hp61, hp7d1, hp31d1 —
× 4 regiões — inteira, não-bio, vapor, impressão digital — × γ ∈ {0,5; 1; 2}). `src/twostage.py`
ganhou predefinições nomeadas (`@v3`, `@v3c`, `@unif72`, `@v4`) e grupos separados por "|"; `@v3`
reproduz o v3 exatamente (diferença máxima 0,0).

`DECISÃO` (registrada antes de ver o resultado da CV 10×6 do v4) — Regra de escolha da submissão
principal nesta rodada: a CV 10×6 favorece o v3 por construção (os especialistas do v3 foram escolhidos
olhando as mesmas amostras), e o teste de seleção em metades favoreceu a mistura. Portanto o **v4 vira
a principal se o F1 médio dele na CV 10×6 não ficar abaixo do v3 por mais que o ruído pareado (0,002)**;
caso contrário, fica o v3. A segunda seleção final será escolhida pela probabilidade simulada de pelo
menos uma das duas passar o piso no privado (110 espectros sorteados das predições fora da dobra).

`RESULTADO` — Modelos baixados: **TabICL** (Qu et al., ICML 2025; código BSD-3, pesos `jingang/TabICL` do
Hugging Face) sobre PCA de 40 componentes do resíduo: AUC nos limpos 0,967 / 0,971 (hp61 não-bio) —
no nível do melhor SVM e bem acima do TabPFN v2 (0,904) —, mas redundante: somado ao v3, +0,0005.
MiniRocket (biblioteca `aeon`): 0,89–0,92. Ambos rodaram num ambiente separado para não alterar o do
projeto (o `aeon` rebaixaria numpy/pandas/scipy). MultiRocket não foi rodado: tem a mesma limitação do
MiniRocket (resumo global de cada filtro, que apaga a posição das linhas).

`RESULTADO` — CV estratificada 10×6 (mesmas dobras do v3; proxy do placar):

| modelo | F1-macro | erros (624) | limpos | ruidosos | recall DM | recall ctrl | erros por repetição |
|---|---|---|---|---|---|---|---|
| v3 (8 especialistas escolhidos) | 0,9692 | 19,2 | 18,0 | 1,2 | 0,982 | 0,956 | 18, 20, 20, 20, 22, 15 |
| **v4 = v3 + unif72 (peso igual)** | 0,9676 ± 0,004 | 20,2 | 19,0 | 1,2 | 0,981 | 0,954 | 19, 23, 19, 21, 23, 16 |
| unif72 sozinho (sem seleção alguma) | 0,9655 | 21,5 | 20,3 | 1,2 | 0,979 | 0,951 | 19, 23, 20, 24, 24, 19 |

CV agrupada 5×3 do v4: F1 0,9366 (v3 0,9376; lb 0,9382): empate.

`RESULTADO` — Teste de seleção em metades com métrica de **erros** (mínimo de erros na metade B, 190
limpos, que não participou da seleção; 40 partições; `experiments/rodada3/shrink_err.py`): guloso
(procedimento do v3) 8,93; uniforme 8,49 (−0,44 ± 0,19); **guloso + uniforme (v4) 8,28 (−0,66 ± 0,15;
melhor em 70% das partições, pior em 20%)**. A CV 10×6 mostra o contrário (v3 com 1 erro a menos) porque
os especialistas do v3 foram escolhidos olhando essas mesmas amostras; fora da seleção, o v4 erra menos.

`DECISÃO` — Pela regra registrada antes do resultado (diferença de F1 0,0016 < 0,002) e pelo teste em
metades, **v4 é a submissão principal** (limiar 0,5).

`PESQUISA` — Escolha da segunda seleção final (a nota privada é a melhor das duas). Simulação: 30 mil
sorteios de 110 espectros das predições fora da dobra do v4 (6 repetições), contando os sorteios com
F1 ≥ 0,96447. Uma submissão v4 a 0,5: 0,52. Pares v4@0,5 + v4@t: t = 0,6 → 0,584; 0,65 → 0,590;
0,7 → 0,585; 0,75 → 0,596; 0,8 → 0,566 (platô entre 0,65 e 0,75). Pares com o v3 pareciam melhores
(até 0,657), mas as predições fora da dobra do v3 herdam o viés de seleção justamente na faixa
limítrofe; não foram usados. Na faixa 0,5–0,7 do v4 há ~35% de controles: a segunda seleção erra mais
em média, mas acerta quando o privado tem controles limítrofes, que é o principal modo de falha da
primeira.

`DECISÃO` — **Segunda seleção = v4 com limiar 0,70** (meio do platô, para não ajustar demais à
simulação).

`AÇÃO` — `src/train_final.py` ganhou `--thr`. Treino final (leitura única do teste):
`submissions/submission_v4.csv` (limiar 0,5; 53,8% DM) e `submissions/submission_v4_t70.csv` (limiar 0,7;
50,8% DM). Validação: 364 linhas, ids do modelo, classes {0, 1}; as duas execuções deram probabilidades
idênticas. Diferenças: v4 × v3 2 espectros, v4 × v3c 4, v4 × lb 4, v4 × lb2 3, v4 × v4_t70 11.

`DECISÃO` — Avaliação honesta do piso no privado (110 espectros, no máximo 3 erros): com a taxa de erro
da CV (3,2%) a chance de uma submissão é ≈ 0,52; com a taxa que o placar público sugere (lb/lb2:
11,5 erros em 254 ≈ 4,5%), ≈ 0,26. O par v4 + v4_t70 soma algo como 7–10 pontos. **Não há como
garantir o piso**: com 110 espectros, 1 erro a mais ou a menos move a nota em ~0,009, e o modelo erra
~20% dos controles limpos (~11 no privado), parte deles provavelmente controles com perfil salivar de
diabetes (a base pública não exclui pré-diabetes). Não usar o placar público para trocar as seleções:
público e privado são disjuntos, e a vantagem da segunda seleção depende só da composição do privado.

`AÇÃO` — Scripts da rodada copiados para `experiments/rodada3/` (caminhos relativos ao repositório, saídas
em `outputs/rodada3/`, LEIAME com ordem de execução e ambiente separado para aeon/TabICL);
`src/expert_library.py` passou a salvar `outputs/expert_library_oof.npz`; `src/twostage.py` com
predefinições `@v3`, `@v3c`, `@unif72`, `@v4`.

`RESULTADO` — Métricas da CV 10×6 da segunda seleção, das mesmas predições fora da dobra do v4
(`outputs/oof_random10/ts__@v4__xgb.npy`, função `report` de `src/lb_proxy.py` com limiar 0,7):
F1-macro 0,9604 ± 0,0012, 24,7 erros em 624 (22,8 limpos, 1,8 ruidosos), recall DM 0,950, recall
controle 0,972. Erra mais em média que o limiar 0,5 (0,9676; 20,2 erros), como esperado: o valor dela
está em acertar quando o privado tem controles limítrofes, não na média.

`AÇÃO` — Slides atualizados (só números agregados; nenhum dado da competição foi enviado): slide
"Entrega" com v4 (limiar 0,5) e v4_t70 (limiar 0,70), privado de 110 espectros, piso = no máximo 3
erros, chance 0,26–0,52 por seleção e +7–10 pontos com o par; slide novo "selecao" (3ª rodada: famílias
testadas, viés de seleção 8,93 → 8,28 erros em 190 limpos, base pública não usada) entre "Textura" e
"Entrega"; "Conclusões" com TabICL/MiniRocket, F1 0,968 e a limitação do viés de seleção atualizada.
Memória do projeto atualizada (tamanho do privado, seleções finais, decisão de não usar a base pública).

### 2026-12-07 — Publicação no GitHub e projeto limpo só com a submissão vencedora

`PROMPT` — "antes crie um repositório para esse projeto no github e suba como está, depois: vá na pasta
Detecção de diabetes, apague tudo que não faça parte da submissão "submission_v4_t70.csv" faca como se
ela fosse a primeira quero um projeto limpo sem nada que n é importante para ela, tira tudo mesmo. faça
como se o projeto fosse feito para essa submissão. claro, o csv ainda deve ser gerado exatamente igual
com o codigo que sobrar porque foi o vencedor entao os outros sao descartados. depois faça um documento
explicando como ele funciona como se fosse uma apresentação completa do projeto que sobrou, o vencedor,
aos detalhes."

`DECISÃO` (do usuário) — Usar o repositório existente `DiegoXavier-hub/Diabetico` (público), com
histórico novo (force push); o histórico antigo (commit "setebaid" com notebooks e CSVs de outro
trabalho) foi salvo em `G:/dev/Diabetico_historico_antigo.bundle`. Por ser público, ficam fora do push:
`rules.md` (texto da competição), o PDF do artigo de terceiros e `submission_template.csv` (arquivo da
competição); os dados já eram excluídos pelo `.gitignore`. Documento final em Markdown no repositório.
