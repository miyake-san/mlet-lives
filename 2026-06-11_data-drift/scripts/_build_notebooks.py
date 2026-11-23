#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Constroi os 3 notebooks da live de Data Drift usando nbformat.

Cada notebook e auto-contido (define seus proprios helpers) e foi pensado
para ~20 minutos de aula. Mapeamento:
  NB1 -> Aula 02 (deteccao estatistica univariada)
  NB2 -> Aulas 04 + 03 (metricas multivariadas + mitigacao)
  NB3 -> Aula 05 + Evidently AI (two-sample/embeddings + relatorios/pipeline)
"""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip("\n"))


def write(cells: list, name: str) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (data-drift-live)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.13"}
    path = NB_DIR / name
    nbf.write(nb, path)
    print("escrito:", path)


# Bloco de bootstrap reutilizado nos 3 notebooks (localiza o dataset).
BOOTSTRAP = """
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (9, 4.5)


def _find_project_root() -> Path:
    for base in [Path.cwd(), *Path.cwd().parents]:
        if (base / "data" / "credito_drift.parquet").exists():
            return base
    raise FileNotFoundError(
        "Dataset nao encontrado. Rode: uv run python scripts/generate_dataset.py"
    )


ROOT = _find_project_root()
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_parquet(ROOT / "data" / "credito_drift.parquet")

NUMERIC = [
    "idade", "renda_mensal", "divida", "score_credito", "tempo_emprego",
    "valor_emprestimo", "taxa_utilizacao_credito", "num_parcelas_atraso",
]
CATEG = ["tipo_residencia", "categoria_risco"]
TARGET = "inadimplente"

ref = df[df["periodo"] == "referencia"].reset_index(drop=True)
prod = df[df["periodo"] == "producao"].reset_index(drop=True)
print(f"Total: {len(df):,} | referencia: {len(ref):,} | producao: {len(prod):,}")
df.head()
""".strip()


# ===================================================================== #
# NOTEBOOK 1 - Deteccao Estatistica de Drift (Aula 02)                   #
# ===================================================================== #
nb1 = []

nb1.append(md(r"""
# Notebook 1 - Deteccao Estatistica de Data Drift

**Live MLET - Data Drift | 2026-06-11 | Bloco 1 (~20 min)**

Base: **Aula 02 - Deteccao Estatistica de Drift de Dados**.

Neste bloco usamos testes de hipotese e metricas de dissimilaridade para
responder a pergunta operacional: *a distribuicao dos dados de producao
mudou em relacao a referencia (treino)?*

Conceitos centrais:

- **Data drift**: a distribuicao das entradas $P(X)$ muda ao longo do tempo.
- **Concept drift**: a relacao $P(Y \mid X)$ muda.
- Modelos de ML assumem que os dados futuros seguem a mesma distribuicao do
  treino; quando isso e violado, a performance degrada (Gama et al., 2014).

Cenario: uma **fintech de credito** treinou um modelo de inadimplencia com
clientes de um perfil e, em producao, o publico mudou (mais jovens, maior
utilizacao de credito, score menor). Vamos detectar isso estatisticamente.
"""))

nb1.append(md("## 1. Setup e carga do dataset (1 milhao de linhas)"))
nb1.append(code(BOOTSTRAP))

nb1.append(md(r"""
## 2. Analise exploratoria: referencia vs producao

Comparamos visualmente as distribuicoes das principais variaveis nos dois
periodos. Deslocamentos visiveis ja sugerem **drift marginal**.
"""))
nb1.append(code("""
feat_plot = ["idade", "renda_mensal", "score_credito", "taxa_utilizacao_credito"]
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, col in zip(axes.ravel(), feat_plot):
    sns.kdeplot(ref[col], ax=ax, label="referencia", fill=True, alpha=0.4)
    sns.kdeplot(prod[col], ax=ax, label="producao", fill=True, alpha=0.4)
    ax.set_title(col)
    ax.legend()
fig.suptitle("Distribuicoes: referencia vs producao", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "nb1_distribuicoes.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb1.append(md(r"""
## 3. Teste de Kolmogorov-Smirnov (KS)

O KS e um teste nao parametrico de duas amostras para variaveis continuas.
Compara as funcoes de distribuicao acumulada (CDFs) empiricas:

$$D_{n,m} = \sup_x \left| F_{\text{ref}}(x) - F_{\text{prod}}(x) \right|$$

Hipotese nula $H_0$: as amostras vem da mesma distribuicao. Um **p-valor < 0,05**
indica drift estatisticamente significativo (Massey, 1951).
"""))
nb1.append(code("""
from scipy import stats

rows = []
for col in NUMERIC:
    s, p = stats.ks_2samp(ref[col].to_numpy(), prod[col].to_numpy())
    rows.append({"feature": col, "ks_stat": s, "p_value": p, "drift_p<0.05": p < 0.05})
ks_df = pd.DataFrame(rows).sort_values("ks_stat", ascending=False).reset_index(drop=True)
ks_df
"""))

nb1.append(md(r"""
## 4. Population Stability Index (PSI)

O PSI mede o quanto a distribuicao de uma variavel se deslocou entre dois
periodos, comparando proporcoes por faixa (bin):

$$\text{PSI} = \sum_i (p_i - q_i)\,\ln\frac{p_i}{q_i}$$

Faixas de interpretacao usuais (Yurdakul & Naranjo, 2020):

| PSI | Interpretacao |
|-----|----------------|
| < 0,10 | estavel |
| 0,10 - 0,25 | drift moderado |
| > 0,25 | drift severo |
"""))
nb1.append(code("""
def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-8) -> float:
    # Bins por quantil da referencia (robusto a outliers).
    quantis = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
    quantis = np.unique(quantis)
    quantis[0], quantis[-1] = -np.inf, np.inf
    r = np.histogram(reference, bins=quantis)[0] / len(reference) + eps
    c = np.histogram(current, bins=quantis)[0] / len(current) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def faixa_psi(v: float) -> str:
    if v < 0.10:
        return "estavel"
    if v < 0.25:
        return "moderado"
    return "severo"


psi_rows = []
for col in NUMERIC:
    v = psi(ref[col].to_numpy(), prod[col].to_numpy())
    psi_rows.append({"feature": col, "psi": v, "faixa": faixa_psi(v)})
psi_df = pd.DataFrame(psi_rows).sort_values("psi", ascending=False).reset_index(drop=True)
psi_df
"""))
nb1.append(code("""
fig, ax = plt.subplots(figsize=(9, 4.5))
cores = {"estavel": "#2ca02c", "moderado": "#ff7f0e", "severo": "#d62728"}
ax.barh(psi_df["feature"], psi_df["psi"], color=[cores[f] for f in psi_df["faixa"]])
for x in (0.10, 0.25):
    ax.axvline(x, ls="--", c="gray", lw=1)
ax.set_title("PSI por feature (verde=estavel, laranja=moderado, vermelho=severo)")
ax.set_xlabel("PSI")
fig.tight_layout()
fig.savefig(OUT / "nb1_psi.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb1.append(md(r"""
## 5. Divergencias KL e Jensen-Shannon

- **KL** (Kullback-Leibler) mede quanto $Q$ diverge de $P$. Nao e simetrica:
  $D_{KL}(P\|Q) = \sum_i P(i)\,\log\frac{P(i)}{Q(i)}$ (Kullback & Leibler, 1951).
- **JS** (Jensen-Shannon) e a versao simetrica e limitada em $[0,1]$ (Lin, 1991):
  $D_{JS}(P\|Q) = \tfrac12 D_{KL}(P\|M) + \tfrac12 D_{KL}(Q\|M)$, com $M=\tfrac12(P+Q)$.
"""))
nb1.append(code("""
def _hist_pq(reference, current, n_bins=30, eps=1e-8):
    alld = np.concatenate([reference, current])
    bins = np.linspace(alld.min(), alld.max(), n_bins + 1)
    p = np.histogram(reference, bins=bins)[0].astype(float) + eps
    q = np.histogram(current, bins=bins)[0].astype(float) + eps
    return p / p.sum(), q / q.sum()


def kl_div(p, q):
    return float(np.sum(p * np.log(p / q)))


def js_div(p, q):
    m = 0.5 * (p + q)
    return float(0.5 * kl_div(p, m) + 0.5 * kl_div(q, m))


div_rows = []
for col in NUMERIC:
    p, q = _hist_pq(ref[col].to_numpy(), prod[col].to_numpy())
    div_rows.append({"feature": col, "KL": kl_div(p, q), "JS": js_div(p, q)})
div_df = pd.DataFrame(div_rows).sort_values("JS", ascending=False).reset_index(drop=True)
div_df
"""))

nb1.append(md(r"""
## 6. Variaveis categoricas: teste Qui-quadrado

Para variaveis categoricas usamos o teste $\chi^2$ de independencia, comparando
as frequencias observadas entre referencia e producao.
"""))
nb1.append(code("""
cat_rows = []
for col in CATEG:
    tabela = pd.crosstab(df["periodo"], df[col])
    chi2, p, dof, _ = stats.chi2_contingency(tabela)
    cat_rows.append({"feature": col, "chi2": chi2, "p_value": p, "drift_p<0.05": p < 0.05})
pd.DataFrame(cat_rows)
"""))

nb1.append(md(r"""
## 7. Consolidacao e o limite dos testes univariados

Reunindo os sinais (KS + PSI), conseguimos um ranking de features com drift.

**Observacao crucial para o proximo bloco:** repare em `renda_mensal`. O drift
*marginal* dela e pequeno (PSI baixo, KS baixo), porque construimos o dataset
mantendo a media da renda quase estavel. Ainda assim, existe um drift real e
perigoso escondido: a **correlacao entre renda e idade se inverteu**. Testes
univariados, por construcao, **nao enxergam** mudancas na relacao entre
variaveis. Esse e o gancho para as metricas multivariadas do Notebook 2.
"""))
nb1.append(code("""
consolidado = (
    ks_df[["feature", "ks_stat"]]
    .merge(psi_df[["feature", "psi", "faixa"]], on="feature")
    .sort_values("psi", ascending=False)
    .reset_index(drop=True)
)
print("Correlacao renda~idade (sinal se inverte, invisivel para testes univariados):")
print(f"  referencia: {ref['renda_mensal'].corr(ref['idade']):+.3f}")
print(f"  producao  : {prod['renda_mensal'].corr(prod['idade']):+.3f}")
consolidado
"""))

nb1.append(md(r"""
## Referencias (Aula 02)

1. Kullback, S., & Leibler, R. A. (1951). *On Information and Sufficiency*. The Annals of Mathematical Statistics, 22(1), 79-86.
2. Lin, J. (1991). *Divergence Measures Based on the Shannon Entropy*. IEEE Trans. on Information Theory, 37(1), 145-151.
3. Massey, F. J. (1951). *The Kolmogorov-Smirnov Test for Goodness of Fit*. JASA, 46(253), 68-78.
4. Yurdakul, B., & Naranjo, J. (2020). *Statistical Properties of the Population Stability Index*. Journal of Risk Model Validation, 14(4), 89-100.
5. Rabanser, S., Gunnemann, S., & Lipton, Z. C. (2019). *Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift*. NeurIPS 2019.
6. Gama, J. et al. (2014). *A Survey on Concept Drift Adaptation*. ACM Computing Surveys, 46(4), 44.
7. Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NIPS 2015.

**Links uteis:** [SciPy KS Test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) - [Evidently AI - Data Drift](https://docs.evidentlyai.com/) - [NannyML](https://nannyml.readthedocs.io/)
"""))

write(nb1, "01_deteccao_estatistica.ipynb")


# ===================================================================== #
# NOTEBOOK 2 - Metricas Avancadas (Aula 04) + Mitigacao (Aula 03)        #
# ===================================================================== #
nb2 = []

nb2.append(md(r"""
# Notebook 2 - Metricas Multivariadas + Estrategias de Mitigacao

**Live MLET - Data Drift | 2026-06-11 | Bloco 2 (~20 min)**

Base: **Aula 04 - Metricas Avancadas para Deteccao de Drift** e
**Aula 03 - Estrategias de Mitigacao de Drift**.

No Notebook 1 vimos que testes univariados detectam deslocamentos marginais,
mas sao cegos a mudancas na **relacao entre variaveis**. Aqui usamos metricas
multivariadas (MMD, Wasserstein, Energy Distance) que capturam exatamente esse
tipo de drift sutil, e depois discutimos **como reagir** a ele.
"""))

nb2.append(md("## 1. Setup e o drift multivariado escondido"))
nb2.append(code(BOOTSTRAP))
nb2.append(code("""
# A correlacao renda~idade se INVERTE entre os periodos (drift multivariado).
samp = 4000
r = ref.sample(samp, random_state=1)
p = prod.sample(samp, random_state=1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
for ax, dd, titulo in [(axes[0], r, "referencia"), (axes[1], p, "producao")]:
    ax.scatter(dd["idade"], dd["renda_mensal"], s=6, alpha=0.25)
    c = dd["renda_mensal"].corr(dd["idade"])
    ax.set_title(f"{titulo} | corr(renda, idade) = {c:+.3f}")
    ax.set_xlabel("idade")
axes[0].set_ylabel("renda_mensal")
fig.suptitle("Inversao de correlacao: drift multivariado sutil", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "nb2_correlacao.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb2.append(md(r"""
## 2. Maximum Mean Discrepancy (MMD) com kernel RBF

A MMD compara duas distribuicoes no espaco de features induzido por um kernel:

$$\text{MMD}^2(P,Q) = \mathbb{E}[k(x,x')] + \mathbb{E}[k(y,y')] - 2\,\mathbb{E}[k(x,y)]$$

com kernel RBF $k(u,v) = \exp(-\gamma\|u-v\|^2)$. A MMD e zero se e somente se
$P = Q$ (Gretton et al., 2012). Usamos a *median heuristic* para definir $\gamma$
e um **teste de permutacao** para obter o p-valor. Como a MMD e $O(n^2)$,
trabalhamos com amostras.
"""))
nb2.append(code("""
from sklearn.metrics.pairwise import rbf_kernel
from scipy.spatial.distance import cdist

# Padronizacao usando estatisticas da REFERENCIA (como em producao real).
mu, sigma = ref[NUMERIC].mean(), ref[NUMERIC].std()
Xr = ((ref[NUMERIC] - mu) / sigma).to_numpy()
Xp = ((prod[NUMERIC] - mu) / sigma).to_numpy()


def median_gamma(A, B, cap=1000, seed=0):
    Z = np.vstack([A, B])
    rng = np.random.default_rng(seed)
    if len(Z) > cap:
        Z = Z[rng.choice(len(Z), cap, replace=False)]
    d = cdist(Z, Z, "sqeuclidean")
    med = np.median(d[d > 0])
    return 1.0 / (2.0 * med) if med > 0 else 1.0


def mmd2(A, B, gamma):
    Kxx, Kyy, Kxy = rbf_kernel(A, A, gamma), rbf_kernel(B, B, gamma), rbf_kernel(A, B, gamma)
    m, n = len(A), len(B)
    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)
    return float(Kxx.sum() / (m * (m - 1)) + Kyy.sum() / (n * (n - 1)) - 2.0 * Kxy.mean())


rng = np.random.default_rng(42)
a = Xr[rng.choice(len(Xr), 800, replace=False)]
b = Xp[rng.choice(len(Xp), 800, replace=False)]
gamma = median_gamma(a, b)
mmd_obs = mmd2(a, b, gamma)

# Teste de permutacao
pool = np.vstack([a, b])
n_a = len(a)
perm = []
for _ in range(200):
    rng.shuffle(pool)
    perm.append(mmd2(pool[:n_a], pool[n_a:], gamma))
perm = np.array(perm)
p_value = float((perm >= mmd_obs).mean())
print(f"MMD^2 observado = {mmd_obs:.5f} | gamma = {gamma:.4f}")
print(f"p-valor (permutacao, 200) = {p_value:.4f} -> drift {'DETECTADO' if p_value < 0.05 else 'nao detectado'}")
"""))

nb2.append(md(r"""
## 3. Wasserstein e Energy Distance

- **Wasserstein** (distancia de transporte otimo) mede o "custo" de transformar
  uma distribuicao na outra; aplicada por feature (Arjovsky et al., 2017).
- **Energy Distance** e uma metrica multivariada baseada em distancias entre
  amostras (Szekely & Rizzo, 2013); como a MMD, e sensivel a estrutura conjunta.
"""))
nb2.append(code("""
from scipy.stats import wasserstein_distance


def energy_distance(A, B, cap=1200, seed=0):
    rng = np.random.default_rng(seed)
    A = A[rng.choice(len(A), min(cap, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(cap, len(B)), replace=False)]
    d_ab = cdist(A, B).mean()
    d_aa = cdist(A, A).mean()
    d_bb = cdist(B, B).mean()
    return float(2 * d_ab - d_aa - d_bb)


w_rows = []
for i, col in enumerate(NUMERIC):
    w = wasserstein_distance(Xr[:, i], Xp[:, i])
    w_rows.append({"feature": col, "wasserstein_padronizado": w})
wass_df = pd.DataFrame(w_rows).sort_values("wasserstein_padronizado", ascending=False)
print("Energy Distance (multivariada, todas as features):",
      round(energy_distance(Xr, Xp), 4))
wass_df.reset_index(drop=True)
"""))

nb2.append(md(r"""
## 4. Univariado x Multivariado: o experimento decisivo

Comparamos diretamente o que cada abordagem enxerga sobre o par
`(renda_mensal, idade)`:

- **PSI univariado** sobre `renda_mensal`: tende a ser baixo (marginal estavel).
- **MMD bivariada** sobre `(renda_mensal, idade)`: alta, porque a *correlacao*
  mudou. E a evidencia pratica do que a Aula 04 chama de "drift que escapa de
  metricas simples".
"""))
nb2.append(code("""
def psi(reference, current, n_bins=10, eps=1e-8):
    q = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    a = np.histogram(reference, bins=q)[0] / len(reference) + eps
    b = np.histogram(current, bins=q)[0] / len(current) + eps
    return float(np.sum((b - a) * np.log(b / a)))


psi_renda = psi(ref["renda_mensal"].to_numpy(), prod["renda_mensal"].to_numpy())

idx = [NUMERIC.index("renda_mensal"), NUMERIC.index("idade")]
a2 = Xr[rng.choice(len(Xr), 800, replace=False)][:, idx]
b2 = Xp[rng.choice(len(Xp), 800, replace=False)][:, idx]
g2 = median_gamma(a2, b2)
mmd_2d = mmd2(a2, b2, g2)

print(f"PSI univariado (renda_mensal)        = {psi_renda:.4f}  -> {'estavel' if psi_renda < 0.1 else 'drift'}")
print(f"MMD^2 bivariada (renda_mensal, idade) = {mmd_2d:.4f}  -> drift multivariado evidente")
"""))

nb2.append(md(r"""
## 5. Mitigacao (Aula 03): detectando o ponto de mudanca com ADWIN

Detectar e so o comeco; e preciso **reagir**. A Aula 03 organiza as respostas em
camadas: emergencial, adaptativa e estrutural. Comecamos pela deteccao online de
ponto de mudanca com **ADWIN** (Bifet & Gavalda, 2007), via `river`, sobre o
fluxo temporal de inadimplencia.
"""))
nb2.append(code("""
from river import drift

fluxo = df.sort_values("timestamp")
stream_y = fluxo["inadimplente"].to_numpy()
# Subamostra temporal para uma demonstracao rapida e legivel.
step = max(1, len(stream_y) // 30000)
stream_y = stream_y[::step]

adwin = drift.ADWIN()
mudancas = []
for i, val in enumerate(stream_y):
    adwin.update(float(val))
    if adwin.drift_detected:
        mudancas.append(i)

roll = pd.Series(stream_y).rolling(500, min_periods=50).mean()
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(roll, lw=1.5, label="taxa de inadimplencia (media movel)")
for j, m in enumerate(mudancas):
    ax.axvline(m, color="red", ls="--", alpha=0.5, label="ADWIN: drift" if j == 0 else None)
ax.set_title(f"ADWIN detectou {len(mudancas)} ponto(s) de mudanca no fluxo")
ax.set_xlabel("indice do fluxo (ordenado por tempo)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "nb2_adwin.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb2.append(md(r"""
## 6. Mitigacao adaptativa: online learning x modelo estatico

Um modelo **estatico** treinado so na referencia tende a degradar conforme o
drift avanca. Um modelo **online** (aprendizado incremental) atualiza-se a cada
exemplo e absorve a mudanca. Comparamos os dois em modo *prequential*
(testar-depois-treinar) sobre o fluxo de producao (Montiel et al., 2021).
"""))
nb2.append(code("""
from river import linear_model, preprocessing, metrics
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Modelo estatico (sklearn): treina so na referencia. Ajustamos em numpy para
# evitar avisos de nomes de features durante a inferencia vetorizada.
Xref_np = ref[NUMERIC].to_numpy()
sc = StandardScaler().fit(Xref_np)
estatico = LogisticRegression(max_iter=1000).fit(sc.transform(Xref_np), ref[TARGET].to_numpy())

# Fluxo de producao ordenado no tempo (subamostrado).
prod_ord = prod.sort_values("timestamp").reset_index(drop=True)
step = max(1, len(prod_ord) // 15000)
prod_ord = prod_ord.iloc[::step].reset_index(drop=True)
Xd = prod_ord[NUMERIC].to_dict("records")
yv = prod_ord[TARGET].to_numpy()

# Predicoes do modelo estatico calculadas de uma vez (vetorizado).
pred_static = estatico.predict(sc.transform(prod_ord[NUMERIC].to_numpy()))

online = preprocessing.StandardScaler() | linear_model.LogisticRegression()
acc_on, acc_st = metrics.Accuracy(), metrics.Accuracy()
curva_on, curva_st = [], []
for xi, yi, yp_st in zip(Xd, yv, pred_static):
    yp_on = online.predict_one(xi)
    if yp_on is not None:
        acc_on.update(int(yi), int(yp_on))
    online.learn_one(xi, int(yi))
    acc_st.update(int(yi), int(yp_st))
    curva_on.append(acc_on.get())
    curva_st.append(acc_st.get())

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(curva_st, label=f"estatico (final={curva_st[-1]:.3f})", lw=1.8)
ax.plot(curva_on, label=f"online/adaptativo (final={curva_on[-1]:.3f})", lw=1.8)
ax.set_title("Acuracia acumulada no fluxo de producao: estatico x online")
ax.set_xlabel("exemplos processados (ordem temporal)")
ax.set_ylabel("acuracia acumulada")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "nb2_online_vs_estatico.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb2.append(md(r"""
## 7. Sintese de mitigacao

| Camada | Quando usar | Exemplo |
|--------|-------------|---------|
| Emergencial | drift abrupto, risco alto | ajuste de limiar, regra de negocio |
| Adaptativa | drift continuo/gradual | online learning, ensembles adaptativos (ADWIN) |
| Estrutural | drift persistente | re-treino com janela deslizante, revisao de features |

A escolha e proporcional a velocidade da mudanca e ao custo do erro
(Gama et al., 2014; Moreno-Torres et al., 2012).
"""))

nb2.append(md(r"""
## Referencias (Aulas 04 e 03)

1. Gretton, A. et al. (2012). *A Kernel Two-Sample Test*. JMLR, 13, 723-773.
2. Gama, J. et al. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), art. 44.
3. Szekely, G. J., & Rizzo, M. L. (2013). *Energy statistics: A class of statistics based on distances*. JSPI, 143(8), 1249-1272.
4. Arjovsky, M., Chintala, S., & Bottou, L. (2017). *Wasserstein GAN*. ICML, PMLR v.70, 214-223.
5. Bifet, A., & Gavalda, R. (2007). *Learning from time-changing data with adaptive windowing*. SIAM SDM.
6. Montiel, J. et al. (2021). *River: machine learning for streaming data in Python*. JMLR, 22(110), 1-8.
7. Moreno-Torres, J. G. et al. (2012). *A unifying view on dataset shift in classification*. Pattern Recognition, 45(1).
8. Bellman, R. (1961). *Adaptive Control Processes: A Guided Tour*. Princeton University Press.

**Links uteis:** [Alibi Detect](https://docs.seldon.io/projects/alibi-detect/en/stable/) - [River](https://riverml.xyz/) - [SciPy Wasserstein](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html)
"""))

write(nb2, "02_metricas_avancadas_e_mitigacao.ipynb")


# ===================================================================== #
# NOTEBOOK 3 - Evidently + Two-Sample/Embeddings (Aula 05) + Pipeline    #
# ===================================================================== #
nb3 = []

nb3.append(md(r"""
# Notebook 3 - Evidently AI, Testes de Duas Amostras e Pipeline de Monitoramento

**Live MLET - Data Drift | 2026-06-11 | Bloco 3 (~20 min)**

Base: **Aula 05 - Drift em Embeddings e Testes de Duas Amostras** + integracao
com a ferramenta **Evidently AI** para relatorios e monitoramento continuo
(conceitos das Aulas 06 e 08).

Fechamos a live com a camada de **ferramenta**: gerar relatorios automaticos de
drift, monitorar a evolucao no tempo e aplicar testes de duas amostras sobre
representacoes vetoriais (embeddings).
"""))

nb3.append(md("## 1. Setup"))
nb3.append(code(BOOTSTRAP))

nb3.append(md(r"""
## 2. Relatorio de drift com Evidently AI

O Evidently calcula drift por coluna e um sumario do dataset automaticamente.
A API (>= 0.7) usa `DataDefinition` + `Dataset` + `Report` com presets.
Como o dataset tem 1 milhao de linhas, **amostramos** para manter o relatorio
leve - pratica comum tambem em producao.
"""))
nb3.append(code("""
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

cols = NUMERIC + CATEG + [TARGET]
ref_s = ref[cols].sample(8000, random_state=42)
prod_s = prod[cols].sample(8000, random_state=42)

data_def = DataDefinition(
    numerical_columns=NUMERIC,
    categorical_columns=CATEG + [TARGET],
)
ref_ds = Dataset.from_pandas(ref_s, data_definition=data_def)
cur_ds = Dataset.from_pandas(prod_s, data_definition=data_def)

report = Report(metrics=[DataDriftPreset(), DataSummaryPreset()])
resultado = report.run(current_data=cur_ds, reference_data=ref_ds)

html_path = OUT / "evidently_drift_report.html"
resultado.save_html(str(html_path))
print(f"Relatorio HTML salvo em: {html_path}")
"""))
nb3.append(code("""
# Extrai um resumo numerico do snapshot do Evidently (estrutura pode variar
# entre versoes, por isso a busca e defensiva).
import json


def achar_drift(obj, achados):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, (int, float)) and ("drift" in kl or "share" in kl):
                achados[str(k)] = v
            achar_drift(v, achados)
    elif isinstance(obj, list):
        for it in obj:
            achar_drift(it, achados)


resumo = {}
try:
    achar_drift(resultado.dict(), resumo)
except Exception as exc:  # noqa: BLE001
    print("Nao foi possivel extrair o dict:", exc)

print("Sinais de drift encontrados no relatorio Evidently:")
for k, v in list(resumo.items())[:15]:
    print(f"  {k}: {v}")
"""))
nb3.append(code("""
# Exibe o relatorio interativo embutido no notebook.
resultado
"""))

nb3.append(md(r"""
## 3. Monitoramento continuo: drift ao longo do tempo

Em producao, nao olhamos drift uma unica vez: medimos em **janelas temporais**.
Aqui calculamos o PSI medio (sobre as features numericas) de cada mes de
producao contra a referencia, e comparamos com a intensidade real de drift
(coluna `drift_intensity_oculto`, que e a "verdade" usada na geracao dos dados).
"""))
nb3.append(code("""
def psi(reference, current, n_bins=10, eps=1e-8):
    q = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    a = np.histogram(reference, bins=q)[0] / len(reference) + eps
    b = np.histogram(current, bins=q)[0] / len(current) + eps
    return float(np.sum((b - a) * np.log(b / a)))


meses = sorted(prod["mes"].unique())
linha = []
for m in meses:
    bloco = prod[prod["mes"] == m]
    psi_medio = np.mean([psi(ref[c].to_numpy(), bloco[c].to_numpy()) for c in NUMERIC])
    linha.append({
        "mes": m,
        "psi_medio": psi_medio,
        "intensidade_real": bloco["drift_intensity_oculto"].mean(),
        "inadimplencia": bloco[TARGET].mean(),
    })
mon = pd.DataFrame(linha)

fig, ax1 = plt.subplots(figsize=(11, 4.3))
ax1.plot(mon["mes"], mon["psi_medio"], "o-", color="#d62728", label="PSI medio (detectado)")
ax1.axhline(0.25, ls="--", c="gray", lw=1)
ax1.set_ylabel("PSI medio", color="#d62728")
ax1.set_xlabel("mes de producao")
ax2 = ax1.twinx()
ax2.plot(mon["mes"], mon["intensidade_real"], "s--", color="#1f77b4", label="intensidade real (oculta)")
ax2.set_ylabel("intensidade real de drift", color="#1f77b4")
ax1.set_title("Monitoramento continuo: PSI detectado acompanha o drift real")
fig.tight_layout()
fig.savefig(OUT / "nb3_monitoramento_temporal.png", dpi=110, bbox_inches="tight")
plt.show()
mon
"""))

nb3.append(md(r"""
## 4. Drift em embeddings e testes de duas amostras (Aula 05)

Em dados nao estruturados (texto, imagem), o drift e medido sobre **embeddings**
- vetores densos que capturam significado semantico (Devlin et al., 2019). Em
producao, esses vetores viriam de um encoder (ex.: BERT). Para manter a live
leve e reprodutivel, usamos como "representacao" o **vetor de features numericas
padronizado** - as tecnicas de deteccao sao as mesmas, pois sao agnosticas a
origem do vetor.

Aplicamos tres tecnicas classicas de *two-sample testing* sobre embeddings:

1. **MMD** com kernel RBF (ja vista no NB2), agora sobre o embedding completo.
2. **Classifier two-sample test** (Lopez-Paz & Oquab, 2017): treinar um
   classificador para separar referencia de producao. Se a AUC for >> 0,5, as
   distribuicoes sao distinguiveis -> ha drift.
3. **Projecao 2D** (PCA / t-SNE) para inspecao visual do deslocamento.
"""))
nb3.append(code("""
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

# "Embedding" = features padronizadas (encoder seria BERT em producao).
scaler = StandardScaler().fit(ref[NUMERIC])
emb_ref = scaler.transform(ref[NUMERIC].sample(4000, random_state=7))
emb_prod = scaler.transform(prod[NUMERIC].sample(4000, random_state=7))

# Classifier two-sample test
X = np.vstack([emb_ref, emb_prod])
y = np.r_[np.zeros(len(emb_ref)), np.ones(len(emb_prod))]
clf = HistGradientBoostingClassifier(max_iter=120, random_state=0)
auc = cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean()
print(f"Classifier two-sample test -> AUC = {auc:.3f}")
print("Interpretacao:", "DRIFT (distribuicoes distinguiveis)" if auc > 0.55 else "sem evidencia forte")
"""))
nb3.append(code("""
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# PCA (rapida) em todo o embedding amostrado
pca = PCA(n_components=2, random_state=0)
proj = pca.fit_transform(X)

# t-SNE em um subconjunto menor (custo maior)
sub = np.r_[np.arange(800), np.arange(len(emb_ref), len(emb_ref) + 800)]
tsne = TSNE(n_components=2, init="pca", perplexity=30, random_state=0)
proj_tsne = tsne.fit_transform(X[sub])
y_sub = y[sub]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for cls, nome, cor in [(0, "referencia", "#1f77b4"), (1, "producao", "#d62728")]:
    mask = y == cls
    axes[0].scatter(proj[mask, 0], proj[mask, 1], s=6, alpha=0.3, label=nome, color=cor)
    maskt = y_sub == cls
    axes[1].scatter(proj_tsne[maskt, 0], proj_tsne[maskt, 1], s=8, alpha=0.5, label=nome, color=cor)
axes[0].set_title("PCA dos embeddings")
axes[1].set_title("t-SNE dos embeddings")
for ax in axes:
    ax.legend()
fig.suptitle("Projecao 2D: separacao entre referencia e producao = drift", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "nb3_embeddings_2d.png", dpi=110, bbox_inches="tight")
plt.show()
"""))

nb3.append(md(r"""
## 5. Fechamento: o pipeline completo de observabilidade de drift

A melhor pratica nao e uma ferramenta isolada, e a combinacao das camadas que
percorremos na live:

1. **Validar** os dados de entrada (schema, ranges, nulos).
2. **Detectar** drift: univariado (NB1) + multivariado (NB2).
3. **Relatar e monitorar** com Evidently ao longo do tempo (NB3).
4. **Agir**: mitigacao em camadas - emergencial, adaptativa, estrutural (NB2).

Ferramentas como Evidently, NannyML e Great Expectations sao complementares e
tornam o modelo em producao observavel e resiliente (Aula 08).
"""))

nb3.append(md(r"""
## Referencias (Aula 05 + ferramentas)

1. Gretton, A. et al. (2012). *A kernel two-sample test*. JMLR, 13, 723-773.
2. Devlin, J. et al. (2019). *BERT: Pre-training of deep bidirectional transformers for language understanding*. NAACL-HLT, 4171-4186.
3. Massey Jr., F. J. (1951). *The Kolmogorov-Smirnov Test for Goodness of Fit*. JASA, 46(253), 68-78.
4. Lopez-Paz, D., & Oquab, M. (2017). *Revisiting classifier two-sample tests*. ICLR.
5. Feldhans, R. et al. (2021). *Drift Detection in Text Data with Document Embeddings*. IDEAL 2021, LNCS 13113, 107-118.
6. Lu, J. et al. (2019). *Learning under concept drift: A review*. IEEE TKDE, 31(12), 2346-2363.
7. Gama, J. et al. (2014). *A survey on concept drift adaptation*. ACM Computing Surveys, 46(4), 44.
8. Greco, S. et al. (2024). *Unsupervised concept drift detection from deep learning representations in real-time*. arXiv:2406.17813.

**Links uteis:** [Evidently AI](https://www.evidentlyai.com/) - [Evidently Docs](https://docs.evidentlyai.com/) - [scikit-learn RBF kernel](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.rbf_kernel.html) - [NannyML](https://www.nannyml.com/)
"""))

write(nb3, "03_evidently_embeddings_pipeline.ipynb")

print("OK - 3 notebooks gerados.")
