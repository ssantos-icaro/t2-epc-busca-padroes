#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera os corpos de tabela LaTeX a partir dos resultados da analise.

Le os arquivos de resultados/*.csv e escreve relatorio/tabelas/*.tex, que sao
incluidos pelo arquivo relatorio/relatorio.tex. Dessa forma, se os dados forem
refeitos, basta rodar analise.py e este script antes de compilar.
"""

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
TAB = RAIZ / "relatorio" / "tabelas"
TAB.mkdir(parents=True, exist_ok=True)

with open(RES / "resumo.json", encoding="utf-8") as f:
    R = json.load(f)

desc = pd.read_csv(RES / "descritivas.csv")
reg = pd.read_csv(RES / "regressao.csv")
diag = pd.read_csv(RES / "diagnosticos.csv")
comp = pd.read_csv(RES / "comparacao.csv").iloc[0]
prev = pd.read_csv(RES / "previsao.csv")
mem = pd.read_csv(RES / "memoria_calculo.csv")
brutos = pd.read_csv(RES / "dados_brutos_apendice.csv")


def raw(v, d=4):
    """Numero no padrao brasileiro, sem os delimitadores de modo matematico."""
    s = f"{v:,.{d}f}"
    neg = s.startswith("-")
    s = s.lstrip("-")
    inteiro, _, frac = s.partition(".")
    inteiro = inteiro.replace(",", r"\,")
    corpo = inteiro if d == 0 else f"{inteiro}{{,}}{frac}"
    return ("-" if neg else "") + corpo


def num(v, d=4):
    return "$" + raw(v, d) + "$"


def numint(v):
    return num(v, 0)


def pval(p):
    return "$< 0{,}001$" if p < 0.001 else num(p, 3)


def escrever(nome, texto):
    # newline="\n" e obrigatorio: CeX trata CRLF como duas quebras de linha,
    # o que insere um \par no meio do tabular e quebra o \bottomrule.
    (TAB / nome).write_text(texto, encoding="utf-8", newline="\n")


# --------------------------------------------------------------- descritivas
linhas = []
for mb in sorted(desc["tamanho_mb"].unique()):
    a = desc[(desc.tamanho_mb == mb) & (desc.algoritmo == "Naive")].iloc[0]
    b = desc[(desc.tamanho_mb == mb) & (desc.algoritmo == "BMH")].iloc[0]
    linhas.append(" & ".join([
        numint(mb),
        num(a.mediana, 3), num(a.media, 3), num(a.desvio_padrao, 3),
        num(a.coeficiente_variacao_pct, 2),
        num(b.mediana, 3), num(b.media, 3), num(b.desvio_padrao, 3),
        num(b.coeficiente_variacao_pct, 2),
    ]) + r" \\")
escrever("descritivas.tex", "\n".join(linhas) + "\n")

# ------------------------------------------------------------------- pares x,y
pares = pd.read_csv(RES / "dados_regressao.csv")
linhas = []
for _, r in pares.iterrows():
    linhas.append(f"{numint(r.tamanho_mb)} & {num(r.Naive_ms, 4)} & "
                  f"{num(r.BMH_ms, 4)} \\\\")
escrever("pares.tex", "\n".join(linhas) + "\n")

# --------------------------------------------------------------- coeficientes
linhas = []
for alg in ("Naive", "BMH"):
    r = reg[reg.algoritmo == alg].iloc[0]
    linhas.append(
        f"{alg} & $b_0$ & {num(r.b0_ms, 4)} & {num(r.ep_b0, 4)} & "
        f"$[{num(r.ic95_b0_inf, 4)};\\ {num(r.ic95_b0_sup, 4)}]$ & "
        f"{num(r.t_b0, 2)} & {pval(r.p_b0)} \\\\")
    linhas.append(
        f" & $b_1$ & {num(r.b1_ms_por_MB, 6)} & {num(r.ep_b1, 6)} & "
        f"$[{num(r.ic95_b1_inf, 6)};\\ {num(r.ic95_b1_sup, 6)}]$ & "
        f"{num(r.t_b1, 2)} & {pval(r.p_b1)} \\\\")
escrever("coeficientes.tex", "\n".join(linhas) + "\n")

# ------------------------------------------------------------ qualidade/ajuste
linhas = []
for alg in ("Naive", "BMH"):
    r = reg[reg.algoritmo == alg].iloc[0]
    linhas.append(" & ".join([
        alg, num(r.r, 6), num(r.r2, 6), num(r.r2_ajustado, 6),
        num(r.s_ms, 4), num(r.mape_pct, 3), num(r.F, 2), pval(r.p_F),
    ]) + r" \\")
escrever("ajuste.tex", "\n".join(linhas) + "\n")

# ---------------------------------------------------------------- diagnosticos
linhas = []
for alg in ("Naive", "BMH"):
    d = diag[diag.algoritmo == alg].iloc[0]
    linhas.append(" & ".join([
        alg, num(d.shapiro_p, 3), num(d.breusch_pagan_p, 3),
        num(d.durbin_watson, 3), num(d.curvatura_p, 3),
        num(d.falta_ajuste_p, 3), num(d.cook_max, 3),
        num(d.dffits_max_abs, 3), num(d.loo_delta_b1_max_pct, 3),
    ]) + r" \\")
escrever("diagnosticos.tex", "\n".join(linhas) + "\n")

# ------------------------------------------------------------------ comparacao
linhas = [
    ("Diferença entre as inclinações (Naive $-$ BMH)",
     f"{num(comp.diferenca_ms_por_MB, 6)}~ms/MB"),
    ("Erro-padrão da diferença", f"{num(comp.ep_diferenca, 6)}~ms/MB"),
    ("Intervalo de confiança de 95\\%",
     f"$[{raw(comp.ic95_inf, 6)};\\ {raw(comp.ic95_sup, 6)}]$~ms/MB"),
    ("Estatística $t$ (Welch)", num(comp.t, 2)),
    ("Graus de liberdade (Satterthwaite)", num(comp.gl, 2)),
    ("Valor-$p$", pval(comp.p)),
    ("Razão entre as inclinações", num(comp.razao_inclinacoes, 3)),
    ("Custo do BMH em relação ao Naive",
     f"${raw(100 - 100 / comp.razao_inclinacoes, 1)}\\%$ menor"),
    ("Vazão estimada do Naive", f"{num(comp.throughput_naive_MB_s, 0)}~MB/s"),
    ("Vazão estimada do BMH", f"{num(comp.throughput_bmh_MB_s, 0)}~MB/s"),
]
escrever("comparacao.tex",
         "\n".join(f"{a} & {b} \\\\" for a, b in linhas) + "\n")

# -------------------------------------------------------------------- previsao
linhas = []
for _, r in prev.iterrows():
    linhas.append(" & ".join([
        r.algoritmo, numint(r.x0_MB), num(r.yhat_ms, 4),
        f"$[{num(r.ic95_media_inf, 4)};\\ {num(r.ic95_media_sup, 4)}]$",
        f"$[{num(r.ip95_indiv_inf, 4)};\\ {num(r.ip95_indiv_sup, 4)}]$",
    ]) + r" \\")
escrever("previsao.tex", "\n".join(linhas) + "\n")

# ------------------------------------------------------------ dados brutos
# Duas metades lado a lado; o total e dividido em duas tabelas para que cada
# uma caiba em uma pagina, sem depender de longtable.
largura = len(brutos) // 2
linhas = []
for i in range(largura):
    cels = []
    for j in (i, i + largura):
        linha = brutos.iloc[j]
        cels += [numint(linha.tamanho_mb), numint(linha.repeticao),
                 num(linha.naive_ms, 4), num(linha.bmh_ms, 4)]
    linhas.append(" & ".join(cels) + r" \\")
metade = len(linhas) // 2
escrever("brutos_a.tex", "\n".join(linhas[:metade]) + "\n")
escrever("brutos_b.tex", "\n".join(linhas[metade:]) + "\n")

# ------------------------------------------------------------ memoria de calculo
rotulos = [
    ("$n$", "n", 0),
    (r"$\sum x_i$", "Sx", 0),
    (r"$\sum y_i$", "Sy", 4),
    (r"$\sum x_i^2$", "Sx2", 0),
    (r"$\sum y_i^2$", "Sy2", 4),
    (r"$\sum x_i y_i$", "Sxy", 4),
    ("$S_{xx}$", "Sxx", 0),
    ("$S_{yy}$", "Syy", 4),
    ("$S_{xy}$", "Sxy_c", 4),
    ("$b_1$", "b1", 6),
    ("$b_0$", "b0", 6),
    ("$r$", "r", 6),
    ("$R^2$", "r2", 6),
    ("$s$ (ms)", "s", 6),
]
valores = {}
for alg in ("Naive", "BMH"):
    dm = mem[mem.algoritmo == alg]
    x, y = dm.x_MB, dm.y_ms
    n = len(dm)
    Sx, Sy = x.sum(), y.sum()
    Sx2, Sy2 = (x ** 2).sum(), (y ** 2).sum()
    Sxy0 = (x * y).sum()
    Sxx = Sx2 - Sx ** 2 / n
    Syy = Sy2 - Sy ** 2 / n
    Sxy = Sxy0 - Sx * Sy / n
    r = reg[reg.algoritmo == alg].iloc[0]
    valores[alg] = {
        "n": n, "Sx": Sx, "Sy": Sy, "Sx2": Sx2, "Sy2": Sy2, "Sxy": Sxy0,
        "Sxx": Sxx, "Syy": Syy, "Sxy_c": Sxy,
        "b1": r.b1_ms_por_MB, "b0": r.b0_ms, "r": r.r, "r2": r.r2,
        "s": r.s_ms,
    }

linhas = []
for tex, chave, casas in rotulos:
    linhas.append(f"{tex} & {num(valores['Naive'][chave], casas)} & "
                  f"{num(valores['BMH'][chave], casas)} \\\\")
escrever("somas.tex", "\n".join(linhas) + "\n")

for alg in ("Naive", "BMH"):
    dm = mem[mem.algoritmo == alg]
    linhas = []
    for _, r in dm.iterrows():
        linhas.append(" & ".join([
            numint(r.x_MB), num(r.y_ms, 4), numint(r.x2), num(r.xy, 4),
            num(r.yhat_ms, 4), num(r.residuo_ms, 4), num(r.residuo2, 6),
            num(r.alavancagem, 4), num(r.cook_D, 4),
        ]) + r" \\")
    escrever(f"memoria_{alg.lower()}.tex", "\n".join(linhas) + "\n")

print("Tabelas LaTeX geradas em", TAB)
