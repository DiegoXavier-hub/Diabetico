# Experimentos da 3ª rodada (busca do piso de F1 0,96447)

Scripts exploratórios desta rodada. Nenhum deles lê o conjunto de teste. Todos rodam a partir da raiz do
repositório e gravam em `outputs/rodada3/`. Resultados e decisões estão em [REGISTRO.md](../../REGISTRO.md)
(seção "3ª rodada: busca do piso").

Protocolo comum (`common.py`): só os 379 espectros de baixo ruído do treino; CV estratificada de 10 dobras ×
4 repetições em duas sementes (1001 para escolher, 2002 para validar); escores fora da dobra padronizados
pela média e o desvio dos escores no treino da dobra. É o mesmo protocolo de `src/expert_library.py`.

Pré-requisito: `src/expert_library.py` já executado (gera `outputs/expert_library_oof.npz`, que o cabeçalho
dos scripts copia para `outputs/rodada3/oof_lib.npz`).

| script | o que faz |
|---|---|
| `look.py`, `norm_probe.py` | mostram que a base é a 1ª derivada da absorbância e que não há normalização escondida |
| `baseline.py` | escores do v3 e do v3c no protocolo comum (`oof_base.npz`) |
| `views_abs.py`, `run_abs.py` | 330 configurações no domínio de absorbância (integral por região, SNV, amida I, área, razões de bandas) |
| `run_peaks.py` | posição, largura e assimetria de 13 bandas pelo cruzamento de zero da derivada; resíduos normalizados por espectro |
| `run_new.py` | SVM com outros C e γ, kernel laplaciano, média de kernels (MKL), logística C maior e L1, kNN cosseno |
| `run_mkl.py` | MKL uniforme sobre famílias inteiras de visões (sem escolha de visão) |
| `run_rocket.py` | MiniRocket/MultiRocket (biblioteca `aeon`) |
| `run_tabicl.py` | TabICL (modelo de fundação tabular, BSD-3) sobre PCA das visões de resíduo |
| `addon.py`, `greedy_all.py` | ganho marginal de cada candidato sobre o v3 e seleção gulosa conjunta |
| `halfsplit.py`, `uniform.py`, `shrink.py`, `shrink_err.py` | **teste do viés de seleção**: escolhe numa metade dos limpos e avalia na outra |
| `hard.py` | controles limpos que todos os modelos erram |
| `pubsize.py`, `floor.py` | tamanho do placar público (254) e do privado (110) a partir das notas; erros que o piso permite |
| `hedge.py`, `hedge_grid.py`, `hedge_pairs.py`, `hedge_v4.py` | simulação do privado (110 espectros sorteados das predições fora da dobra) para escolher o par de seleções finais |

## Ambiente separado (MiniRocket e TabICL)

O `aeon` exige versões de numpy/pandas/scipy mais antigas que as do projeto, e o TabICL exige PyTorch. Para
não alterar o ambiente principal, eles rodam num ambiente à parte:

```bash
uv venv .venv-extra --python 3.12
uv pip install --python .venv-extra/bin/python aeon "scikit-learn<1.9" pandas scipy joblib
uv pip install --python .venv-extra/bin/python tabicl --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
.venv-extra/bin/python -I experiments/rodada3/run_rocket.py 8 mini
.venv-extra/bin/python -I experiments/rodada3/run_tabicl.py "hp61_nonbio,hp7d1_vap" 40 4
```

O TabICL baixa os pesos (`jingang/TabICL`) do Hugging Face na primeira execução.

## Ordem sugerida (ambiente principal)

```bash
.venv/bin/python -I experiments/rodada3/baseline.py
.venv/bin/python -I experiments/rodada3/run_abs.py
.venv/bin/python -I experiments/rodada3/run_new.py 11
.venv/bin/python -I experiments/rodada3/run_peaks.py
.venv/bin/python -I experiments/rodada3/run_mkl.py 16
.venv/bin/python -I experiments/rodada3/greedy_all.py oof_lib.npz oof_new.npz oof_abs.npz oof_peaks.npz
.venv/bin/python -I experiments/rodada3/shrink_err.py
.venv/bin/python -I experiments/rodada3/hedge_v4.py      # depois de src/lb_proxy.py com ts:@v4:xgb e ts:@unif72:xgb
```
