# Revisão de literatura — detecção de diabetes por espectroscopia vibracional e ML

Levantamento feito em 2026-12-06 para o projeto final de Mineração de Dados (UFU, 2026/2).
Cada item traz o que foi usado no projeto. Números citados vêm dos resumos e textos consultados.

## 1. Trabalhos diretamente ligados à base da competição (grupo UFU)

| Referência | Amostra / técnica | Métodos | Resultado principal | O que levamos para o projeto |
|---|---|---|---|---|
| Caixeta et al., *PLoS One* 2020 — "Salivary molecular spectroscopy… monitoring tool for diabetes mellitus during insulin treatment" ([PMC7077825](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7077825/)) | Saliva de ratos, ATR-FTIR | Análise de bandas | Primeira prova de conceito do grupo para saliva + ATR-FTIR em DM | Motivação da modalidade |
| Caixeta et al., *Diagnostics* 13(8):1396, 2023 — "Salivary ATR-FTIR Spectroscopy Coupled with SVM Classification for Screening of T2DM" ([PMC10137088](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10137088/)) | 68 sujeitos (23 não-DM, 45 DM2 descontrolados), saliva | LDA, SVM, SHAP | SVM: sensibilidade 93,3%, especificidade 74%, acurácia 87%. Bandas 2962, 1641 e 1073 cm⁻¹ maiores em DM2 | SVM como baseline forte; bandas para validar a interpretação (VIP/SHAP) |
| Andrade, Sabino-Silva & Carneiro, SBCAS 2024 — "Evolutionary NAS for T2DM Diagnosis from Salivary ATR-FTIR" ([SBC](https://sol.sbc.org.br/index.php/sbcas/article/download/28840/28645)) — PDF na pasta do projeto | Mesmos 68 sujeitos; 51 treino / 17 teste | CNN 1D com arquitetura buscada por Algoritmo Genético (fitness = AUC em CV 4-fold) | Melhor: acurácia balanceada 0,83, **F1-macro 0,86**, recall DM 1,0, especificidade 0,67 | Referência de desempenho (F1-macro 0,86); justificativa para CNN 1D; dificuldade com a classe controle (minoritária) |

## 2. FTIR/IR para diabetes em outros biofluidos

- **Pang et al., *Analyst* 149:497–506, 2024** — soro, ATR-FTIR, 111 DM + 111 pré-DM + 333 saudáveis; PCA-LDA com
  acurácia global de 97% e sensibilidade menor no grupo DM (~91%).
  ([RSC](https://pubs.rsc.org/en/content/articlehtml/2024/an/d3an01519j)) → PCA-LDA entra como baseline quimiométrico clássico.
- **Eissa et al., *Cell Reports Medicine* 5(7), 2024** — "Plasma infrared fingerprinting with machine learning enables
  single-measurement multi-phenotype health screening": 5.184 amostras de plasma de 3.169 pessoas, classificação
  multitarefa (dislipidemia, hipertensão, pré-diabetes, DM2). Mostra robustez a variações de manuseio e regime de medição
  ([PMC11293328](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11293328/)) → reforça que efeitos de **regime de medição**
  precisam ser controlados, como fizemos com o ruído.
- **Sánchez-Brito et al., *Biomed. Signal Process. Control* 69:102855, 2021** — FTIR de saliva em grande coorte, ANN e
  SVM confiáveis para DM2 (DOI 10.1016/j.bspc.2021.102855).
- **Sousa et al., *Diabetol. Metab. Syndr.* 2010** — IR de saliva: 100% no treino e 88,2% na validação → exemplo
  clássico do **gap treino/validação** em amostras pequenas.
- **Delrue et al., *J. Pers. Med.* 2023** — revisão sobre IR de saliva em várias doenças
  ([PMC10301939](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10301939/)).
- **Gestational DM, ATR-FTIR + análise multivariada** ([PMC7648639](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7648639/)).

## 3. Dados sintéticos de espectros FTIR

- **"Synthetic Data Augmentation for Robust Classification of Diabetic vs Non-Diabetic Blood FTIR Spectra",
  *Information* 17(7):638, 2026** ([MDPI](https://www.mdpi.com/2078-2489/17/7/638)) — autoencoders e GANs geram espectros
  com correlação >0,998 com os reais; **espectros do AE são mais fáceis de distinguir dos reais** do que os da GAN.
  Variações ligadas a DM em carboidratos (1000–1200), amida I (~1650) e lipídios (3000–3500 cm⁻¹).
  → Relevante porque a base da competição mistura espectros **reais e artificiais**: geradores deixam assinaturas
  (como o nível de ruído) que um classificador pode explorar.
- **Revisão *Chem. Rev.* 2025 sobre IA generativa e augmentation em espectroscopia** (>100 artigos)
  ([PMC12257459](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12257459/)).
- **Bjerrum et al., 2017 — augmentation de espectros para CNN** ([arXiv:1710.01927](https://arxiv.org/pdf/1710.01927))
  — deslocamento, escala e ruído como augmentations físicas, usadas na nossa CNN.

## 4. Métodos: PLS-DA, CNN 1D e comparação

- **PLS-DA sobreajusta facilmente; exige validação rigorosa** — Westerhuis et al., *Metabolomics* 2008, "Assessment of
  PLSDA cross validation" ([Springer](https://link.springer.com/article/10.1007/s11306-007-0099-6)); Szymańska et al.
  2012 (dupla validação cruzada + testes de permutação, [Springer](https://link.springer.com/article/10.1007/s11306-011-0330-3)).
  → Usamos **nested CV** para o número de componentes e reportamos média ± dp entre repetições.
- **Morais et al., *Nature Protocols* 2020** — tutorial de classificação multivariada para espectroscopia vibracional em
  amostras biológicas (pré-processamento, seleção de variáveis, atribuição de bandas: amida I ~1650 cm⁻¹, C=O de
  lipídios ~1750 cm⁻¹).
- **VIP (Variable Importance in Projection)** como critério de importância no PLS; VIP < 0,8 costuma indicar variáveis
  pouco relevantes, mas a seleção por VIP é instável entre partições e deve ser validada.
- **Krohling et al. 2023 — "1D CNNs and ML algorithms for spectral data classification"**
  ([arXiv:2301.10746](https://arxiv.org/pdf/2301.10746)): em 7 bases, a CNN 1D ganha sem pré-processamento; com
  Savitzky–Golay, o **PLS-DA fica em geral logo atrás da CNN**. Os autores alertam para o regime de poucas amostras.
- **Acquarelli et al., *Anal. Chim. Acta* 954:22–31, 2017** — CNN rasa vs PLS-LDA: 86% vs 62% sem pré-processamento e 96% vs 89% com
  pré-processamento; a CNN depende menos do pré-processamento.
- **Mokari, Guo & Bocklitz, *Molecules* 28:6886, 2023** — revisão de pré-processamento, modelagem clássica e deep learning
  em IR ([MDPI](https://mdpi.com/1420-3049/28/19/6886)).

## 5. Modelos de última geração para dados tabulares pequenos

- **TabPFN v2 — Hollmann et al., *Nature* 637:319–326, 2025**, "Accurate predictions on small data with a tabular
  foundation model" ([PubMed 39780007](https://pubmed.ncbi.nlm.nih.gov/39780007/)): transformer pré-treinado em ~130
  milhões de bases sintéticas; supera árvores e modelos profundos em bases de até 10 mil amostras. Reanálises críticas:
  [arXiv:2502.17361](https://arxiv.org/pdf/2502.17361), [arXiv:2505.20003](https://arxiv.org/pdf/2505.20003).
  TabPFN-2.5 (nov/2025) amplia para 50 mil amostras e 2.000 features
  ([arXiv:2511.08667](https://arxiv.org/html/2511.08667v2)), mas exige aceite de licença.
- **Gradient boosting (XGBoost, LightGBM, CatBoost)** — referência em dados tabulares; no nosso caso exploram mais o
  atalho de ruído (ver REGISTRO.md).
- **Ensembles em espectroscopia** — "What is to Be Gained by Ensemble Models in Analysis of Spectroscopic Data?"
  ([arXiv:2404.02184](https://arxiv.org/abs/2404.02184)): ensembles superaram consistentemente os modelos candidatos em
  espectros de MIR de leite. Seleção gulosa de ensembles: Caruana et al., ICML 2004.

## 6. Aprendizado por atalho (shortcut learning) e confundidores de aquisição

- **Geirhos et al., *Nature Machine Intelligence* 2020** — "Shortcut learning in deep neural networks".
- **DeGrave et al., *Nat. Mach. Intell.* 2021** — IA para COVID em radiografia "seleciona atalhos em vez de sinal"
  ([PMC7523163](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7523163/)).
- **Ong Ly et al., *npj Digital Medicine* 2024** — desempenho superestimado em até ~20% por atalhos ligados a vieses
  ocultos de aquisição ([Nature](https://www.nature.com/articles/s41746-024-01118-4.pdf)).
- **Benchmark de mitigação de atalhos por desentrelaçamento de features (2026)**
  ([arXiv:2602.18502](https://arxiv.org/html/2602.18502v1)).
  → Base do nosso diagnóstico: o nível de ruído separa as classes (AUC 0,87) sem ser biologia. Medimos dependência
  com **testes de estresse contrafactuais** e mitigamos com **transplante de ruído** e restrição às regiões biológicas.

## 7. Bases públicas consideradas como "extra"

| Base | Tamanho | Modalidade | Decisão |
|---|---|---|---|
| **CDC Diabetes Health Indicators** (BRFSS 2015, UCI id 891) — [UCI](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) | **253.680 pessoas**, 21 variáveis | Questionário de saúde | **Usada** como estudo complementar (maior base real rotulada); não pode ser misturada ao FTIR |
| Raman de pele para DM2 — Guevara et al., *Biomed. Opt. Express* 9(10), 2018 (Kaggle `codina/raman-spectroscopy-of-diabetes`; [MathWorks](https://uk.mathworks.com/matlabcentral/fileexchange/68938-raman-spectroscopy-to-screen-diabetes-mellitus)) | ~20 pacientes, vários sítios | Espectroscopia Raman | Mais próxima da modalidade, mas pequena e exige credencial Kaggle — não usada |
| Plasma IR (Eissa et al. 2024) | 5.184 amostras | FTIR de plasma | Dados não públicos para download direto |

Resultados de referência na base CDC: AUC de 0,82–0,83 para LightGBM/XGBoost/logística no alvo binário original
([Research Square rs-10241635](https://www.researchsquare.com/article/rs-10241635/v1)). Trabalhos que relatam AUC ≈ 0,99 usam
SMOTE antes da divisão treino/teste ou alvos reformulados
([arXiv:2512.02023](https://arxiv.org/pdf/2512.02023)) — vale citar como exemplo de vazamento.
