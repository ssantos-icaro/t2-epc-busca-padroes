#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analise.py
-------------------------------------------------------------------------------
Analise estatistica do experimento "tamanho do texto x tempo de busca de padrao
em C (Naive vs Boyer-Moore-Horspool)".

Entradas:
  dados/medicoes.csv
  dados/metadados_benchmark.txt

Saidas:
  resultados/descritivas.csv
  resultados/dados_regressao.csv
  resultados/regressao.csv
  resultados/anova.csv
  resultados/diagnosticos.csv
  resultados/memoria_calculo.csv
  resultados/previsao.csv
  resultados/comparacao.csv
  resultados/resumo.json
  figuras/fig1_dispersao_regressao.png
  figuras/fig2_diagnosticos_residuos.png
  figuras/fig3_boxplots.png
  figuras/fig4_comparacao.png

Autor: Icaro Rafael dos Santos Silva
Disciplina: Estatistica e Probabilidade para Computacao - 2026.2
-------------------------------------------------------------------------------
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"
RESULTADOS.mkdir(exist_ok=True)
FIGURAS.mkdir(exist_ok=True)

ALGORITMOS = ["Naive", "BMH"]
CORES = {"Naive": "#1f4e79", "BMH": "#c55a11"}
MARCADORES = {"Naive": "o", "BMH": "s"}
X0_PREVISAO = 20.0  # MB (dentro da faixa experimental)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Funcoes estatisticas
# ---------------------------------------------------------------------------
def ajustar_regressao(x: np.ndarray, y: np.ndarray) -> dict:
    """Ajusta y = b0 + b1*x e retorna estimativas, erros-padrao e testes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    xbar = x.mean()
    ybar = y.mean()
    sxx = np.sum((x - xbar) ** 2)
    syy = np.sum((y - ybar) ** 2)
    sxy = np.sum((x - xbar) * (y - ybar))

    b1 = sxy / sxx
    b0 = ybar - b1 * xbar
    yhat = b0 + b1 * x
    e = y - yhat

    sse = float(np.sum(e ** 2))
    ssr = float(np.sum((yhat - ybar) ** 2))
    sst = float(np.sum((y - ybar) ** 2))
    gl_res = n - 2
    s = math.sqrt(sse / gl_res)

    se_b1 = s / math.sqrt(sxx)
    se_b0 = s * math.sqrt(1.0 / n + xbar ** 2 / sxx)

    t_b1 = b1 / se_b1
    p_b1 = 2.0 * st.t.sf(abs(t_b1), gl_res)
    t_b0 = b0 / se_b0
    p_b0 = 2.0 * st.t.sf(abs(t_b0), gl_res)
    t_crit = st.t.ppf(0.975, gl_res)
    ic_b1 = (b1 - t_crit * se_b1, b1 + t_crit * se_b1)
    ic_b0 = (b0 - t_crit * se_b0, b0 + t_crit * se_b0)

    f_stat = (ssr / 1.0) / (sse / gl_res)
    p_f = st.f.sf(f_stat, 1, gl_res)

    r = sxy / math.sqrt(sxx * syy)
    r2 = r ** 2
    r2_adj = 1.0 - (1.0 - r2) * (n - 1) / (n - 2)

    # Erro percentual absoluto medio (em relacao a y observado)
    mape = float(np.mean(np.abs(e / y)) * 100.0)

    return {
        "n": n,
        "xbar": float(xbar),
        "ybar": float(ybar),
        "Sxx": float(sxx),
        "Syy": float(syy),
        "Sxy": float(sxy),
        "b0": float(b0),
        "b1": float(b1),
        "se_b0": float(se_b0),
        "se_b1": float(se_b1),
        "t_b0": float(t_b0),
        "p_b0": float(p_b0),
        "t_b1": float(t_b1),
        "p_b1": float(p_b1),
        "ic95_b0": [float(ic_b0[0]), float(ic_b0[1])],
        "ic95_b1": [float(ic_b1[0]), float(ic_b1[1])],
        "r": float(r),
        "r2": float(r2),
        "r2_adj": float(r2_adj),
        "sse": sse,
        "ssr": ssr,
        "sst": sst,
        "gl_res": gl_res,
        "s": float(s),
        "f": float(f_stat),
        "p_f": float(p_f),
        "mape": mape,
        "yhat": yhat,
        "residuos": e,
        "x": x,
        "y": y,
        "tcrit": float(t_crit),
    }


def diagnosticos(x: np.ndarray, y: np.ndarray, ajuste: dict) -> dict:
    """Testes e medidas de diagnostico do modelo linear simples."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    e = ajuste["residuos"]
    n = len(x)
    s2 = ajuste["s"] ** 2

    # Normalidade dos residuos
    sh_w, sh_p = st.shapiro(e)

    # Breusch-Pagan: regressao auxiliar de e^2 em x
    coef_bp = np.polyfit(x, e ** 2, 1)
    e2_hat = np.polyval(coef_bp, x)
    ssr_bp = np.sum((e2_hat - np.mean(e ** 2)) ** 2)
    sst_bp = np.sum((e ** 2 - np.mean(e ** 2)) ** 2)
    r2_bp = ssr_bp / sst_bp if sst_bp > 0 else 0.0
    lm_bp = n * r2_bp
    p_bp = st.chi2.sf(lm_bp, 1)

    # Durbin-Watson
    dw = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))

    # Alavancagem, distancia de Cook e DFFITS
    h = 1.0 / n + (x - x.mean()) ** 2 / ajuste["Sxx"]
    cook = (e ** 2 / (2.0 * s2)) * h / (1.0 - h) ** 2
    dffits = (e / ajuste["s"]) * np.sqrt(h / (1.0 - h) ** 2)

    # Sensibilidade: reajuste removendo cada ponto (leave-one-out)
    loo_b1 = []
    loo_b0 = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        xi, yi = x[mask], y[mask]
        sxx_i = np.sum((xi - xi.mean()) ** 2)
        sxy_i = np.sum((xi - xi.mean()) * (yi - yi.mean()))
        b1_i = sxy_i / sxx_i
        loo_b1.append(b1_i)
        loo_b0.append(yi.mean() - b1_i * xi.mean())
    loo_b1 = np.array(loo_b1)
    loo_b0 = np.array(loo_b0)

    # Teste de curvatura: inclusao de x^2
    X2 = np.column_stack([np.ones(n), x, x ** 2])
    beta2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    e2 = y - X2 @ beta2
    gl2 = n - 3
    s2_2 = float(np.sum(e2 ** 2) / gl2)
    cov2 = s2_2 * np.linalg.inv(X2.T @ X2)
    t_curv = float(beta2[2] / math.sqrt(cov2[2, 2]))
    p_curv = float(2.0 * st.t.sf(abs(t_curv), gl2))

    # Spearman (robustez da monotonicidade)
    rho_s, p_s = st.spearmanr(x, y)

    return {
        "shapiro_W": float(sh_w),
        "shapiro_p": float(sh_p),
        "bp_LM": float(lm_bp),
        "bp_p": float(p_bp),
        "dw": dw,
        "max_cook": float(np.max(cook)),
        "cook_4n": float(4.0 / n),
        "curvatura_b2": float(beta2[2]),
        "curvatura_t": t_curv,
        "curvatura_p": p_curv,
        "spearman_rho": float(rho_s),
        "spearman_p": float(p_s),
        "leverage": h,
        "cook": cook,
        "dffits_max_abs": float(np.max(np.abs(dffits))),
        "loo_b1_min": float(loo_b1.min()),
        "loo_b1_max": float(loo_b1.max()),
        "loo_delta_b1_max_pct": float(np.max(np.abs(loo_b1 - ajuste["b1"]))
                                      / ajuste["b1"] * 100.0),
        "loo_b0_min": float(loo_b0.min()),
        "loo_b0_max": float(loo_b0.max()),
        "dffits": dffits,
    }


def falta_de_ajuste(dados: pd.DataFrame, algoritmo: str, ajuste: dict) -> dict:
    """ANOVA de falta de ajuste usando as repeticoes como erro puro.

    Separa a soma de quadrados residual (em relacao ao modelo linear) em
    componente de falta de ajuste e componente de erro puro.
    """
    sub = dados[dados["algoritmo"] == algoritmo]
    y = sub["tempo_ms"].to_numpy(dtype=float)
    xi = sub["tamanho_mb"].to_numpy(dtype=float)
    yhat = ajuste["b0"] + ajuste["b1"] * xi
    medias_nivel = sub.groupby("tamanho_mb")["tempo_ms"].transform("mean").to_numpy()

    ss_res = float(np.sum((y - yhat) ** 2))
    ss_pe = float(np.sum((y - medias_nivel) ** 2))
    ss_lof = ss_res - ss_pe

    k = sub["tamanho_mb"].nunique()
    m = sub.groupby("tamanho_mb").size().iloc[0]
    gl_lof = k - 2
    gl_pe = len(sub) - k

    f_lof = (ss_lof / gl_lof) / (ss_pe / gl_pe)
    p_lof = float(st.f.sf(f_lof, gl_lof, gl_pe))

    return {
        "lof_ss": float(ss_lof),
        "lof_gl": int(gl_lof),
        "lof_qm": float(ss_lof / gl_lof),
        "pe_ss": float(ss_pe),
        "pe_gl": int(gl_pe),
        "pe_qm": float(ss_pe / gl_pe),
        "lof_F": float(f_lof),
        "lof_p": p_lof,
        "m_repeticoes": int(m),
    }


def previsao(x: np.ndarray, ajuste: dict, x0: float) -> dict:
    """Intervalo de confianca da media e intervalo de previsao individual."""
    n = ajuste["n"]
    s = ajuste["s"]
    tcrit = ajuste["tcrit"]
    xbar = ajuste["xbar"]
    sxx = ajuste["Sxx"]
    y0 = ajuste["b0"] + ajuste["b1"] * x0
    h0 = 1.0 / n + (x0 - xbar) ** 2 / sxx
    meia_largura_ic = tcrit * s * math.sqrt(h0)
    meia_largura_ip = tcrit * s * math.sqrt(1.0 + h0)
    return {
        "x0": float(x0),
        "yhat": float(y0),
        "ic95_media": [float(y0 - meia_largura_ic), float(y0 + meia_largura_ic)],
        "ip95_individual": [float(y0 - meia_largura_ip), float(y0 + meia_largura_ip)],
        "h0": float(h0),
    }


def comparar_slopes(aj1: dict, aj2: dict) -> dict:
    """Teste t de Welch para diferenca entre duas inclinacoes independentes."""
    dif = aj1["b1"] - aj2["b1"]
    se = math.sqrt(aj1["se_b1"] ** 2 + aj2["se_b1"] ** 2)
    t = dif / se

    v1 = aj1["se_b1"] ** 2
    v2 = aj2["se_b1"] ** 2
    gl1 = aj1["gl_res"]
    gl2 = aj2["gl_res"]
    df = (v1 + v2) ** 2 / (v1 ** 2 / gl1 + v2 ** 2 / gl2)
    p = 2.0 * st.t.sf(abs(t), df)
    tcrit = st.t.ppf(0.975, df)
    ic = (dif - tcrit * se, dif + tcrit * se)

    return {
        "diferenca": float(dif),
        "se_diferenca": float(se),
        "t": float(t),
        "gl": float(df),
        "p": float(p),
        "ic95": [float(ic[0]), float(ic[1])],
        "razao_inclinacoes": float(aj1["b1"] / aj2["b1"]),
        "ganho_percentual": float((aj1["b1"] / aj2["b1"] - 1.0) * 100.0),
        "throughput_naive_MB_s": float(1000.0 / aj1["b1"]),
        "throughput_bmh_MB_s": float(1000.0 / aj2["b1"]),
    }


# ---------------------------------------------------------------------------
# Leitura e validacao
# ---------------------------------------------------------------------------
arq = DADOS / "medicoes.csv"
df = pd.read_csv(arq)

esperado = len(ALGORITMOS) * 15 * 12
assert len(df) == esperado, f"Esperadas {esperado} linhas; encontradas {len(df)}"
assert df["ocorrencias"].nunique() == 1 and int(df["ocorrencias"].iloc[0]) == 2, \
    "As ocorrencias encontradas devem ser iguais a 2 em todos os ensaios."
assert (df["tempo_ms"] > 0).all(), "Ha tempos nao positivos."
assert df.groupby(["tamanho_mb", "algoritmo"]).size().eq(12).all(), \
    "Cada nivel/algoritmo deve ter 12 repeticoes."

# Mediana das repeticoes em cada nivel (estimador robusto adotado)
med = (df.groupby(["tamanho_mb", "algoritmo"])["tempo_ms"]
         .median()
         .unstack("algoritmo")
         .sort_index())
x = med.index.to_numpy(dtype=float)
y_naive = med["Naive"].to_numpy(dtype=float)
y_bmh = med["BMH"].to_numpy(dtype=float)

# ---------------------------------------------------------------------------
# Descritivas
# ---------------------------------------------------------------------------
desc = (df.groupby(["tamanho_mb", "algoritmo"])["tempo_ms"]
          .agg(n="count", media="mean", desvio_padrao="std", mediana="median",
               minimo="min", maximo="max",
               q1=lambda s: s.quantile(0.25),
               q3=lambda s: s.quantile(0.75))
          .reset_index())
desc["coeficiente_variacao_pct"] = 100.0 * desc["desvio_padrao"] / desc["media"]
desc["amplitude"] = desc["maximo"] - desc["minimo"]
desc = desc[["tamanho_mb", "algoritmo", "n", "media", "desvio_padrao",
             "coeficiente_variacao_pct", "mediana", "minimo", "q1", "q3",
             "maximo", "amplitude"]]
desc.to_csv(RESULTADOS / "descritivas.csv", index=False)

dados_reg = pd.DataFrame({"tamanho_mb": x, "Naive_ms": y_naive, "BMH_ms": y_bmh})
dados_reg.to_csv(RESULTADOS / "dados_regressao.csv", index=False)

# ---------------------------------------------------------------------------
# Ajustes, diagnosticos e previsoes
# ---------------------------------------------------------------------------
ajustes = {
    "Naive": ajustar_regressao(x, y_naive),
    "BMH": ajustar_regressao(x, y_bmh),
}
diags = {a: diagnosticos(x, ajustes[a]["y"], ajustes[a]) for a in ALGORITMOS}
for a in ALGORITMOS:
    diags[a].update(falta_de_ajuste(df, a, ajustes[a]))
previsoes = {a: previsao(x, ajustes[a], X0_PREVISAO) for a in ALGORITMOS}
comp = comparar_slopes(ajustes["Naive"], ajustes["BMH"])

# Tabela de regressao
linhas_reg = []
for a in ALGORITMOS:
    r = ajustes[a]
    linhas_reg.append({
        "algoritmo": a,
        "r": r["r"],
        "r2": r["r2"],
        "r2_ajustado": r["r2_adj"],
        "b0_ms": r["b0"],
        "ep_b0": r["se_b0"],
        "ic95_b0_inf": r["ic95_b0"][0],
        "ic95_b0_sup": r["ic95_b0"][1],
        "t_b0": r["t_b0"],
        "p_b0": r["p_b0"],
        "b1_ms_por_MB": r["b1"],
        "ep_b1": r["se_b1"],
        "ic95_b1_inf": r["ic95_b1"][0],
        "ic95_b1_sup": r["ic95_b1"][1],
        "t_b1": r["t_b1"],
        "p_b1": r["p_b1"],
        "s_ms": r["s"],
        "mape_pct": r["mape"],
        "F": r["f"],
        "p_F": r["p_f"],
    })
reg_df = pd.DataFrame(linhas_reg)
reg_df.to_csv(RESULTADOS / "regressao.csv", index=False)

# ANOVA
linhas_anova = []
for a in ALGORITMOS:
    r = ajustes[a]
    linhas_anova += [
        {"algoritmo": a, "fonte": "Regressao", "gl": 1, "SQ": r["ssr"],
         "QM": r["ssr"], "F": r["f"], "p": r["p_f"]},
        {"algoritmo": a, "fonte": "Residuo", "gl": r["gl_res"], "SQ": r["sse"],
         "QM": r["sse"] / r["gl_res"], "F": np.nan, "p": np.nan},
        {"algoritmo": a, "fonte": "Total", "gl": r["n"] - 1, "SQ": r["sst"],
         "QM": np.nan, "F": np.nan, "p": np.nan},
    ]
anova_df = pd.DataFrame(linhas_anova)
anova_df.to_csv(RESULTADOS / "anova.csv", index=False)

# Diagnosticos
linhas_diag = []
for a in ALGORITMOS:
    d = diags[a]
    linhas_diag.append({
        "algoritmo": a,
        "shapiro_W": d["shapiro_W"],
        "shapiro_p": d["shapiro_p"],
        "breusch_pagan_LM": d["bp_LM"],
        "breusch_pagan_p": d["bp_p"],
        "durbin_watson": d["dw"],
        "curvatura_b2": d["curvatura_b2"],
        "curvatura_t": d["curvatura_t"],
        "curvatura_p": d["curvatura_p"],
        "spearman_rho": d["spearman_rho"],
        "spearman_p": d["spearman_p"],
        "cook_max": d["max_cook"],
        "cook_limite_4n": d["cook_4n"],
        "dffits_max_abs": d["dffits_max_abs"],
        "loo_b1_min": d["loo_b1_min"],
        "loo_b1_max": d["loo_b1_max"],
        "loo_delta_b1_max_pct": d["loo_delta_b1_max_pct"],
        "falta_ajuste_F": d["lof_F"],
        "falta_ajuste_gl": d["lof_gl"],
        "falta_ajuste_p": d["lof_p"],
        "erro_puro_gl": d["pe_gl"],
    })
diag_df = pd.DataFrame(linhas_diag)
diag_df.to_csv(RESULTADOS / "diagnosticos.csv", index=False)

# Previsao
linhas_prev = []
for a in ALGORITMOS:
    p = previsoes[a]
    linhas_prev.append({
        "algoritmo": a,
        "x0_MB": p["x0"],
        "yhat_ms": p["yhat"],
        "ic95_media_inf": p["ic95_media"][0],
        "ic95_media_sup": p["ic95_media"][1],
        "ip95_indiv_inf": p["ip95_individual"][0],
        "ip95_indiv_sup": p["ip95_individual"][1],
    })
prev_df = pd.DataFrame(linhas_prev)
prev_df.to_csv(RESULTADOS / "previsao.csv", index=False)

# Comparacao das inclinacoes
comp_df = pd.DataFrame([{
    "diferenca_ms_por_MB": comp["diferenca"],
    "ep_diferenca": comp["se_diferenca"],
    "t": comp["t"],
    "gl": comp["gl"],
    "p": comp["p"],
    "ic95_inf": comp["ic95"][0],
    "ic95_sup": comp["ic95"][1],
    "razao_inclinacoes": comp["razao_inclinacoes"],
    "ganho_percentual": comp["ganho_percentual"],
    "throughput_naive_MB_s": comp["throughput_naive_MB_s"],
    "throughput_bmh_MB_s": comp["throughput_bmh_MB_s"],
}])
comp_df.to_csv(RESULTADOS / "comparacao.csv", index=False)

# Memoria de calculo (valores ponto a ponto)
linhas_mem = []
for a in ALGORITMOS:
    r = ajustes[a]
    d = diags[a]
    for i in range(len(x)):
        linhas_mem.append({
            "algoritmo": a,
            "x_MB": x[i],
            "y_ms": r["y"][i],
            "x2": x[i] ** 2,
            "xy": x[i] * r["y"][i],
            "yhat_ms": r["yhat"][i],
            "residuo_ms": r["residuos"][i],
            "residuo2": r["residuos"][i] ** 2,
            "residuo_padronizado": r["residuos"][i] / r["s"],
            "alavancagem": d["leverage"][i],
            "cook_D": d["cook"][i],
        })
mem_df = pd.DataFrame(linhas_mem)
mem_df.to_csv(RESULTADOS / "memoria_calculo.csv", index=False)

# Dados brutos em formato largo para o apendice
brutos = df.pivot_table(index=["tamanho_mb", "repeticao"], columns="algoritmo",
                        values="tempo_ms").reset_index()
brutos = brutos[["tamanho_mb", "repeticao", "Naive", "BMH"]]
brutos.columns = ["tamanho_mb", "repeticao", "naive_ms", "bmh_ms"]
brutos["ocorrencias"] = 2
brutos = brutos.sort_values(["tamanho_mb", "repeticao"])
brutos.to_csv(RESULTADOS / "dados_brutos_apendice.csv", index=False)

# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
# Figura 1 - dispersao + retas ajustadas
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for a, y in (("Naive", y_naive), ("BMH", y_bmh)):
    r = ajustes[a]
    ax.scatter(x, y, s=40, color=CORES[a], marker=MARCADORES[a],
               edgecolor="white", linewidth=0.7, zorder=3,
               label=f"{a} (medianas observadas)")
    xx = np.linspace(x.min() * 0.95, x.max() * 1.05, 200)
    ax.plot(xx, r["b0"] + r["b1"] * xx, color=CORES[a], linewidth=1.8,
            label=(f"{a}: ŷ = {r['b0']:.3f} + {r['b1']:.4f} x\n"
                   f"R² = {r['r2']:.6f}"))
ax.set_xlabel("Tamanho do texto (MB)")
ax.set_ylabel("Tempo de busca (ms)")
ax.set_title("Tempo de busca em função do tamanho do texto")
ax.set_xlim(0, 32)
ax.set_ylim(0, 34)
ax.legend(loc="upper left", fontsize=8.5)
fig.savefig(FIGURAS / "fig1_dispersao_regressao.png")
plt.close(fig)

# Figura 2 - diagnosticos dos residuos
fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6))
for i, a in enumerate(ALGORITMOS):
    r = ajustes[a]
    e = r["residuos"]
    ax1 = axes[i, 0]
    ax1.scatter(r["yhat"], e, s=34, color=CORES[a], edgecolor="white",
                linewidth=0.6, zorder=3)
    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xlabel("Valores ajustados (ms)")
    ax1.set_ylabel("Resíduos (ms)")
    ax1.set_title(f"Resíduos vs. ajustados — {a}")

    ax2 = axes[i, 1]
    (osm, osr), (slope, intercept, _) = st.probplot(e, dist="norm", fit=True)
    ax2.scatter(osm, osr, s=34, color=CORES[a], edgecolor="white",
                linewidth=0.6, zorder=3)
    ax2.plot(osm, slope * osm + intercept, color="black", linewidth=1.0)
    ax2.set_xlabel("Quantis teóricos (normal padrão)")
    ax2.set_ylabel("Resíduos padronizados")
    ax2.set_title(f"Q-Q normal — {a}")
fig.tight_layout()
fig.savefig(FIGURAS / "fig2_diagnosticos_residuos.png")
plt.close(fig)

# Figura 3 - boxplots das repeticoes por tamanho
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharex=True)
for ax, a in zip(axes, ALGORITMOS):
    dados_a = [df[(df["tamanho_mb"] == mb) & (df["algoritmo"] == a)]["tempo_ms"].to_numpy()
               for mb in sorted(df["tamanho_mb"].unique())]
    bp = ax.boxplot(dados_a, positions=range(len(dados_a)), widths=0.6,
                    patch_artist=True, showfliers=True,
                    medianprops={"color": "black", "linewidth": 1.2},
                    boxprops={"facecolor": CORES[a], "alpha": 0.35,
                              "edgecolor": CORES[a]},
                    whiskerprops={"color": CORES[a]},
                    capprops={"color": CORES[a]},
                    flierprops={"marker": "o", "markersize": 3,
                                "markerfacecolor": CORES[a],
                                "markeredgecolor": CORES[a], "alpha": 0.7})
    ax.set_title(f"Repetições — {a}")
    ax.set_ylabel("Tempo de busca (ms)")
    ax.set_xlabel("Tamanho do texto (MB)")
    ax.set_xticks(range(len(dados_a)))
    ax.set_xticklabels([str(int(v)) for v in sorted(df["tamanho_mb"].unique())],
                       rotation=45, fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / "fig3_boxplots.png")
plt.close(fig)

# Figura 4 - comparacao das inclinacoes e razao dos tempos
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
ax = axes[0]
slopes = [ajustes[a]["b1"] for a in ALGORITMOS]
erros = [ajustes[a]["se_b1"] for a in ALGORITMOS]
tcrit = [ajustes[a]["tcrit"] for a in ALGORITMOS]
barras = ax.bar(ALGORITMOS, slopes, color=[CORES[a] for a in ALGORITMOS],
                width=0.55, alpha=0.85)
ax.errorbar(ALGORITMOS, slopes,
            yerr=[tcrit[i] * erros[i] for i in range(2)],
            fmt="none", ecolor="black", capsize=5, linewidth=1.2)
for i, a in enumerate(ALGORITMOS):
    ax.text(i, slopes[i] + 0.03, f"{slopes[i]:.4f}\nms/MB", ha="center",
            va="bottom", fontsize=9)
ax.set_ylabel("Inclinação (ms/MB)")
ax.set_title("Inclinação estimada com IC 95%")
ax.set_ylim(0, max(slopes) * 1.28)

ax = axes[1]
razoes = y_naive / y_bmh
ax.plot(x, razoes, marker="o", color="#444444", linewidth=1.2,
        markersize=5, markerfacecolor="white")
ax.axhline(comp["razao_inclinacoes"], color="#c00000", linestyle="--",
           linewidth=1.2,
           label=f"razão das inclinações = {comp['razao_inclinacoes']:.2f}")
ax.set_xlabel("Tamanho do texto (MB)")
ax.set_ylabel("Tempo Naive / tempo BMH")
ax.set_title("Razão dos tempos medianos por tamanho")
ax.set_ylim(0, max(razoes) * 1.18)
ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout()
fig.savefig(FIGURAS / "fig4_comparacao.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Resumo em JSON
# ---------------------------------------------------------------------------
def limpar_json(obj):
    if isinstance(obj, dict):
        return {k: limpar_json(v) for k, v in obj.items()
                if k not in {"yhat", "residuos", "x", "y", "leverage", "cook"}}
    if isinstance(obj, list):
        return [limpar_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return limpar_json(obj.tolist())
    return obj


resumo = {
    "config": {
        "n_niveis": int(len(x)),
        "repeticoes": 12,
        "x_min": float(x.min()),
        "x_max": float(x.max()),
        "x0_previsao": X0_PREVISAO,
        "tamanho_padrao": 16,
        "total_medicoes": int(len(df)),
    },
    "verificacoes": {
        "todas_ocorrencias_2": True,
        "repeticoes_por_nivel": 12,
    },
    "descritivas_resumo": {
        "cv_mediano_Naive": float(desc[desc.algoritmo == "Naive"]
                                  ["coeficiente_variacao_pct"].median()),
        "cv_mediano_BMH": float(desc[desc.algoritmo == "BMH"]
                                ["coeficiente_variacao_pct"].median()),
        "cv_maximo_Naive": float(desc[desc.algoritmo == "Naive"]
                                 ["coeficiente_variacao_pct"].max()),
        "cv_maximo_BMH": float(desc[desc.algoritmo == "BMH"]
                               ["coeficiente_variacao_pct"].max()),
        "tempo_mediano_2MB_Naive": float(med.loc[2, "Naive"]),
        "tempo_mediano_2MB_BMH": float(med.loc[2, "BMH"]),
        "tempo_mediano_30MB_Naive": float(med.loc[30, "Naive"]),
        "tempo_mediano_30MB_BMH": float(med.loc[30, "BMH"]),
    },
    "regressao": {a: limpar_json(ajustes[a]) for a in ALGORITMOS},
    "diagnosticos": {a: limpar_json(diags[a]) for a in ALGORITMOS},
    "previsao": {a: limpar_json(previsoes[a]) for a in ALGORITMOS},
    "comparacao": limpar_json(comp),
}
with open(RESULTADOS / "resumo.json", "w", encoding="utf-8") as f:
    json.dump(resumo, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# Relatorio no console
# ---------------------------------------------------------------------------
print("=" * 78)
print("ANALISE ESTATISTICA — BUSCA DE PADRAO EM C (NAIVE vs BMH)")
print("=" * 78)
print(f"Medicoes: {len(df)} | niveis: {len(x)} | repeticoes por nivel: 12")
print(f"Tamanhos: {x.min():.0f} a {x.max():.0f} MB | padrao: 16 bytes")
print(f"Ocorrencias verificadas em todos os ensaios: 2")
print()
for a in ALGORITMOS:
    r = ajustes[a]
    d = diags[a]
    print(f"--- {a} ---")
    print(f"  r = {r['r']:.8f} | R2 = {r['r2']:.8f}")
    print(f"  y = {r['b0']:.6f} + {r['b1']:.6f} x   (x em MB, y em ms)")
    print(f"  EP(b1) = {r['se_b1']:.6f} | IC95(b1) = "
          f"[{r['ic95_b1'][0]:.6f}; {r['ic95_b1'][1]:.6f}]")
    print(f"  t = {r['t_b1']:.3f} | p = {r['p_b1']:.3e} | s = {r['s']:.6f} ms")
    print(f"  MAPE = {r['mape']:.4f}% | F = {r['f']:.2f} | p(F) = {r['p_f']:.3e}")
    print(f"  Shapiro p = {d['shapiro_p']:.4f} | BP p = {d['bp_p']:.4f} | "
          f"DW = {d['dw']:.3f}")
    print(f"  curvatura b2 = {d['curvatura_b2']:.3e} (p = {d['curvatura_p']:.4f})")
    print(f"  falta de ajuste: F = {d['lof_F']:.4f} | p = {d['lof_p']:.4f} "
          f"| gl = {d['lof_gl']}, {d['pe_gl']}")
    print(f"  Cook max = {d['max_cook']:.4f} (limite 4/n = {d['cook_4n']:.4f}) "
          f"| DFFITS max = {d['dffits_max_abs']:.4f}")
    print(f"  leave-one-out: b1 em [{d['loo_b1_min']:.6f}; "
          f"{d['loo_b1_max']:.6f}] (variacao maxima "
          f"{d['loo_delta_b1_max_pct']:.3f}%)")
    print()
print("--- Comparacao das inclinacoes ---")
print(f"  diferenca = {comp['diferenca']:.6f} ms/MB | IC95 = "
      f"[{comp['ic95'][0]:.6f}; {comp['ic95'][1]:.6f}]")
print(f"  t = {comp['t']:.3f} | gl = {comp['gl']:.2f} | p = {comp['p']:.3e}")
print(f"  razao = {comp['razao_inclinacoes']:.3f} | ganho = "
      f"{comp['ganho_percentual']:.1f}%")
print(f"  throughput: Naive = {comp['throughput_naive_MB_s']:.1f} MB/s | "
      f"BMH = {comp['throughput_bmh_MB_s']:.1f} MB/s")
print()
print("--- Previsao para 20 MB ---")
for a in ALGORITMOS:
    p = previsoes[a]
    print(f"  {a}: yhat = {p['yhat']:.4f} ms | IC95 media = "
          f"[{p['ic95_media'][0]:.4f}; {p['ic95_media'][1]:.4f}] | "
          f"IP95 = [{p['ip95_individual'][0]:.4f}; {p['ip95_individual'][1]:.4f}]")
print()
print("Arquivos gerados em resultados/ e figuras/.")
