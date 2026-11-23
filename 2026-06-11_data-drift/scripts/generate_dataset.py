#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gerador do dataset sintetico da live de Data Drift (2026-06-11).

Gera 1.000.000 de instancias simulando uma fintech de credito, combinando
DOIS tipos de drift discutidos no material da disciplina:

1. Drift MARGINAL (Aula 02 - Deteccao Estatistica de Drift de Dados):
   deslocamento das distribuicoes individuais (idade, taxa de utilizacao,
   proporcoes categoricas, score) entre o periodo de referencia e o de
   producao. E capturado por testes univariados como Kolmogorov-Smirnov,
   PSI, KL e JS.

2. Drift MULTIVARIADO (Aula 04 - Metricas Avancadas para Deteccao de Drift):
   inversao da correlacao renda~idade. A media marginal de `renda_mensal` e
   mantida praticamente estavel, mas o SINAL da correlacao com `idade` se
   inverte (positiva na referencia, negativa na producao). Esse drift escapa
   de testes univariados e so e capturado por metricas multivariadas como
   MMD (kernel RBF), distancia de Wasserstein e Energy Distance.

O drift na producao e GRADUAL: a intensidade cresce ao longo do tempo, o que
permite construir narrativas de monitoramento continuo (Aula 06) sobre janelas
temporais.

Referencias:
    Gama, J. et al. (2014). A Survey on Concept Drift Adaptation.
        ACM Computing Surveys, 46(4), art. 44.
    Gretton, A. et al. (2012). A Kernel Two-Sample Test. JMLR, 13, 723-773.
    Yurdakul, B.; Naranjo, J. (2020). Statistical Properties of the
        Population Stability Index. J. of Risk Model Validation, 14(4).

Uso:
    uv run python scripts/generate_dataset.py
    uv run python scripts/generate_dataset.py --n-rows 1000000 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuracao das categorias e suas proporcoes (referencia vs producao)
# --------------------------------------------------------------------------- #
RESIDENCIA_CATS = np.array(["aluguel", "proprio", "financiado"])
RESIDENCIA_REF = np.array([0.50, 0.30, 0.20])
RESIDENCIA_PROD = np.array([0.30, 0.25, 0.45])

RISCO_CATS = np.array(["Baixo", "Medio", "Alto"])
RISCO_REF = np.array([0.50, 0.30, 0.20])
RISCO_PROD = np.array([0.25, 0.35, 0.40])


def _sample_categorical(
    rng: np.random.Generator,
    categories: np.ndarray,
    prob_matrix: np.ndarray,
) -> np.ndarray:
    """Amostra categorias por linha a partir de uma matriz de probabilidades.

    Args:
        rng: Gerador de numeros aleatorios.
        categories: Vetor (k,) com os rotulos das categorias.
        prob_matrix: Matriz (n, k) onde cada linha soma 1.

    Returns:
        Vetor (n,) com as categorias amostradas.
    """
    cdf = np.cumsum(prob_matrix, axis=1)
    u = rng.random(prob_matrix.shape[0])[:, None]
    idx = (u >= cdf).sum(axis=1)
    idx = np.clip(idx, 0, len(categories) - 1)
    return categories[idx]


def _generate_block(
    rng: np.random.Generator,
    n: int,
    lam: np.ndarray,
    periodo: str,
    timestamps: np.ndarray,
) -> pd.DataFrame:
    """Gera um bloco de dados parametrizado pela intensidade de drift `lam`.

    Com `lam = 0` o bloco e a distribuicao de referencia. Conforme `lam`
    cresce em direcao a 1, aplicam-se os deslocamentos marginais e a inversao
    de correlacao renda~idade.

    Args:
        rng: Gerador aleatorio.
        n: Numero de linhas.
        lam: Vetor (n,) de intensidade de drift por linha, em [0, 1].
        periodo: Rotulo do periodo ("referencia" ou "producao").
        timestamps: Vetor (n,) datetime64 com o instante de cada registro.

    Returns:
        DataFrame com o bloco gerado.
    """
    # --- idade: drift MARGINAL (media 40 -> 33) -------------------------- #
    idade = rng.normal(40.0 - 7.0 * lam, 10.0, size=n)
    idade = np.clip(idade, 18, 80)

    # --- renda_mensal: drift MULTIVARIADO (inversao de correlacao) ------- #
    # slope: +80 (lam=0) -> -80 (lam=1); intercepto compensa para manter a
    # media marginal de renda aproximadamente estavel (~5200).
    slope = 80.0 * (1.0 - 2.0 * lam)
    intercept = 2000.0 + 5840.0 * lam
    renda_mensal = intercept + slope * idade + rng.normal(0.0, 1500.0, size=n)
    renda_mensal = np.clip(renda_mensal, 500, 30000)

    # --- divida: correlacionada com renda -------------------------------- #
    divida = 0.30 * renda_mensal + rng.normal(0.0, 3000.0, size=n)
    divida = np.clip(divida, 0, 200000)

    # --- score_credito: cai com utilizacao e com o drift (marginal) ------ #
    ratio = np.where(renda_mensal > 0, divida / renda_mensal, 1.0)
    score_credito = 750.0 - 180.0 * ratio - 80.0 * lam + rng.normal(0.0, 40.0, size=n)
    score_credito = np.clip(score_credito, 300, 1000)

    # --- tempo_emprego: correlacionado com idade ------------------------- #
    tempo_emprego = 0.30 * (idade - 18.0) + rng.normal(0.0, 3.0, size=n)
    tempo_emprego = np.clip(tempo_emprego, 0, 40)

    # --- valor_emprestimo: drift MARGINAL -------------------------------- #
    valor_emprestimo = rng.normal(15000.0 - 3000.0 * lam, 8000.0, size=n)
    valor_emprestimo = np.clip(valor_emprestimo, 500, 100000)

    # --- taxa_utilizacao_credito: drift MARGINAL (0.30 -> 0.50) ---------- #
    taxa_utilizacao_credito = rng.normal(0.30 + 0.20 * lam, 0.15, size=n)
    taxa_utilizacao_credito = np.clip(taxa_utilizacao_credito, 0.0, 1.0)

    # --- num_parcelas_atraso: drift MARGINAL (Poisson 1.0 -> 2.5) -------- #
    num_parcelas_atraso = rng.poisson(1.0 + 1.5 * lam).astype(int)
    num_parcelas_atraso = np.clip(num_parcelas_atraso, 0, 20)

    # --- categoricas: drift de proporcao (marginal) --------------------- #
    lam_col = lam[:, None]
    res_probs = (1.0 - lam_col) * RESIDENCIA_REF + lam_col * RESIDENCIA_PROD
    risco_probs = (1.0 - lam_col) * RISCO_REF + lam_col * RISCO_PROD
    tipo_residencia = _sample_categorical(rng, RESIDENCIA_CATS, res_probs)
    categoria_risco = _sample_categorical(rng, RISCO_CATS, risco_probs)

    # --- inadimplente: alvo (concept + prior shift) --------------------- #
    base_rate = 0.12 + 0.10 * lam
    score_norm = (score_credito - 300.0) / 700.0
    prob = base_rate + (1.0 - score_norm) * 0.20 + taxa_utilizacao_credito * 0.15
    prob = np.clip(prob, 0.01, 0.95)
    inadimplente = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "periodo": periodo,
            "idade": idade,
            "renda_mensal": renda_mensal,
            "divida": divida,
            "score_credito": score_credito,
            "tempo_emprego": tempo_emprego,
            "valor_emprestimo": valor_emprestimo,
            "taxa_utilizacao_credito": taxa_utilizacao_credito,
            "num_parcelas_atraso": num_parcelas_atraso,
            "tipo_residencia": tipo_residencia,
            "categoria_risco": categoria_risco,
            "inadimplente": inadimplente,
            "drift_intensity_oculto": np.round(lam, 4),
        }
    )


def generate_dataset(n_rows: int = 1_000_000, seed: int = 42) -> pd.DataFrame:
    """Gera o dataset completo (referencia + producao) com drift gradual.

    Args:
        n_rows: Total de linhas (dividido igualmente entre os dois periodos).
        seed: Semente para reprodutibilidade.

    Returns:
        DataFrame com `n_rows` linhas.
    """
    rng = np.random.default_rng(seed)
    n_ref = n_rows // 2
    n_prod = n_rows - n_ref

    # Referencia: 6 meses (jan-jun/2025), sem drift (lam = 0).
    ref_start = np.datetime64("2025-01-01")
    ref_offsets = rng.integers(0, 181, size=n_ref)
    ref_ts = ref_start + ref_offsets.astype("timedelta64[D]")
    lam_ref = np.zeros(n_ref)
    df_ref = _generate_block(rng, n_ref, lam_ref, "referencia", ref_ts)

    # Producao: 6 meses (jul-dez/2025), drift GRADUAL (lam 0.35 -> 1.0).
    prod_start = np.datetime64("2025-07-01")
    prod_offsets = rng.integers(0, 184, size=n_prod)
    prod_ts = prod_start + prod_offsets.astype("timedelta64[D]")
    t = prod_offsets / 183.0
    lam_prod = 0.35 + 0.65 * t
    df_prod = _generate_block(rng, n_prod, lam_prod, "producao", prod_ts)

    df = pd.concat([df_ref, df_prod], ignore_index=True)
    df["mes"] = pd.to_datetime(df["timestamp"]).dt.to_period("M").astype(str)
    return df


def _drift_summary(df: pd.DataFrame) -> str:
    """Monta um resumo textual evidenciando os dois tipos de drift."""
    ref = df[df["periodo"] == "referencia"]
    prod = df[df["periodo"] == "producao"]
    corr_ref = ref["renda_mensal"].corr(ref["idade"])
    corr_prod = prod["renda_mensal"].corr(prod["idade"])
    lines = [
        f"Total de linhas:           {len(df):,}",
        f"  referencia:              {len(ref):,}",
        f"  producao:                {len(prod):,}",
        "",
        "DRIFT MARGINAL (Aula 02) - medias por periodo:",
        f"  idade            ref={ref['idade'].mean():6.2f}  prod={prod['idade'].mean():6.2f}",
        f"  taxa_utilizacao  ref={ref['taxa_utilizacao_credito'].mean():6.3f}  prod={prod['taxa_utilizacao_credito'].mean():6.3f}",
        f"  score_credito    ref={ref['score_credito'].mean():6.1f}  prod={prod['score_credito'].mean():6.1f}",
        f"  inadimplencia    ref={ref['inadimplente'].mean():6.1%}  prod={prod['inadimplente'].mean():6.1%}",
        "",
        "DRIFT MULTIVARIADO (Aula 04) - inversao de correlacao renda~idade:",
        f"  corr(renda, idade) ref={corr_ref:+.3f}   prod={corr_prod:+.3f}",
        f"  media renda        ref={ref['renda_mensal'].mean():8.1f}  prod={prod['renda_mensal'].mean():8.1f}  (marginal ~estavel)",
    ]
    return "\n".join(lines)


def main() -> None:
    """Ponto de entrada da CLI."""
    parser = argparse.ArgumentParser(description="Gera o dataset de drift da live.")
    parser.add_argument("--n-rows", type=int, default=1_000_000, help="Total de linhas.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatoria.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Gerando {args.n_rows:,} linhas (seed={args.seed})...")
    df = generate_dataset(n_rows=args.n_rows, seed=args.seed)

    parquet_path = data_dir / "credito_drift.parquet"
    df.to_parquet(parquet_path, index=False)

    sample_path = data_dir / "credito_drift_amostra.csv"
    df.sample(n=min(10_000, len(df)), random_state=args.seed).to_csv(
        sample_path, index=False
    )

    summary = _drift_summary(df)
    (data_dir / "RESUMO_DRIFT.txt").write_text(summary, encoding="utf-8")

    print(summary)
    print(f"\nParquet salvo em: {parquet_path}")
    print(f"Amostra CSV (10k) em: {sample_path}")


if __name__ == "__main__":
    main()
