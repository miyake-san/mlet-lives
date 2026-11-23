# Live MLET — Data Drift (2026-06-11)

Material pratico de uma live de 60 minutos sobre **deteccao, metricas avancadas
e mitigacao de Data Drift**, construido a partir do repositorio academico
[`9mlet-data-drift`](../../9mlet-data-drift/). O conteudo prioriza as
**Aulas 2 a 5** da disciplina e integra a ferramenta **Evidently AI** para
geracao de relatorios e monitoramento.

## Conteudo

| Notebook | Tema | Base (aula) | Duracao |
|----------|------|-------------|---------|
| [`01_deteccao_estatistica.ipynb`](notebooks/01_deteccao_estatistica.ipynb) | KS, PSI, KL, JS, Qui-quadrado | Aula 02 | ~20 min |
| [`02_metricas_avancadas_e_mitigacao.ipynb`](notebooks/02_metricas_avancadas_e_mitigacao.ipynb) | MMD, Wasserstein, Energy Distance + ADWIN/online learning | Aulas 04 + 03 | ~20 min |
| [`03_evidently_embeddings_pipeline.ipynb`](notebooks/03_evidently_embeddings_pipeline.ipynb) | Evidently AI, two-sample tests, embeddings, monitoramento | Aula 05 + 06/08 | ~20 min |

O roteiro de apresentacao esta em
[`SCRIPT_AULA_60MIN.md`](SCRIPT_AULA_60MIN.md).

## Dataset (1 milhao de linhas)

Gerado por [`scripts/generate_dataset.py`](scripts/generate_dataset.py),
simula uma **fintech de credito** com 500 mil registros de referencia e 500 mil
de producao, combinando dois tipos de drift:

- **Drift marginal (Aula 02):** deslocamento das distribuicoes individuais
  (idade 40 -> 35, taxa de utilizacao 0,30 -> 0,44, score 671 -> 616), capturado
  por testes univariados (KS, PSI, KL, JS).
- **Drift multivariado (Aula 04):** a correlacao `renda_mensal`~`idade` se
  **inverte** (+0,47 na referencia -> -0,18 na producao) enquanto a media
  marginal da renda permanece quase estavel (~5200 -> ~4985). Esse drift escapa
  de testes univariados e so e capturado por MMD, Wasserstein e Energy Distance.

O drift na producao e **gradual** no tempo (coluna `timestamp` cobrindo
jul–dez/2025), permitindo a narrativa de monitoramento continuo do Notebook 3.

Saidas em `data/`:
- `credito_drift.parquet` — dataset completo (1.000.000 linhas).
- `credito_drift_amostra.csv` — amostra de 10 mil linhas para inspecao rapida.
- `RESUMO_DRIFT.txt` — resumo numerico evidenciando os dois tipos de drift.

## Como executar

Pre-requisito: [uv](https://docs.astral.sh/uv/) instalado. O ambiente usa
**Python 3.13** com as versoes mais recentes das bibliotecas.

```powershell
cd mlet-lives/2026-06-11_data-drift

# 1. Sincroniza o ambiente (cria .venv com base no pyproject.toml/uv.lock)
uv sync

# 2. Gera o dataset de 1 milhao de linhas
uv run python scripts/generate_dataset.py

# 3a. Abre o JupyterLab para a live
uv run jupyter lab

# 3b. (Opcional) Executa os notebooks de ponta a ponta, sem abrir a UI
uv run python scripts/_run_nb.py notebooks/01_deteccao_estatistica.ipynb
uv run python scripts/_run_nb.py notebooks/02_metricas_avancadas_e_mitigacao.ipynb
uv run python scripts/_run_nb.py notebooks/03_evidently_embeddings_pipeline.ipynb
```

O relatorio interativo do Evidently e salvo em
`outputs/evidently_drift_report.html` (gerado pelo Notebook 3).

## Estrutura

```
2026-06-11_data-drift/
├── README.md                       # Este arquivo
├── SCRIPT_AULA_60MIN.md            # Roteiro da live (3 x 20 min)
├── pyproject.toml                  # Dependencias (UV, Python 3.13)
├── uv.lock                         # Lockfile do ambiente
├── data/                           # Dataset gerado (parquet + amostra CSV)
├── notebooks/                      # 3 notebooks da live
├── outputs/                        # Figuras (.png) e relatorio Evidently (.html)
└── scripts/
    ├── generate_dataset.py         # Gerador do dataset de 1M linhas
    ├── _build_notebooks.py         # Reconstroi os notebooks (nbformat)
    └── _run_nb.py                  # Executa um notebook de ponta a ponta
```

## Bibliotecas principais

Python 3.13 · numpy 2.4 · pandas 3.0 · scipy 1.17 · scikit-learn 1.9 ·
matplotlib 3.10 · seaborn 0.13 · pyarrow 24 · **evidently 0.7.21** · river 0.25 ·
jupyterlab 4.5.

## Referencias

As referencias bibliograficas completas estao incluidas ao final de cada
notebook, organizadas por aula de origem (Aulas 2 a 5), seguindo o material do
repositorio `9mlet-data-drift`. Destaques transversais:

- Gama, J. et al. (2014). *A Survey on Concept Drift Adaptation*. ACM Computing Surveys, 46(4), 44.
- Gretton, A. et al. (2012). *A Kernel Two-Sample Test*. JMLR, 13, 723–773.
- Yurdakul, B., & Naranjo, J. (2020). *Statistical Properties of the Population Stability Index*. J. of Risk Model Validation, 14(4).
- Bifet, A., & Gavalda, R. (2007). *Learning from time-changing data with adaptive windowing*. SIAM SDM.
- Lopez-Paz, D., & Oquab, M. (2017). *Revisiting classifier two-sample tests*. ICLR.
