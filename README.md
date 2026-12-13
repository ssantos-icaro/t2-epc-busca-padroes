# T2 — Correlação e regressão linear na busca de padrões em C

Trabalho 2 da disciplina **Estatística e Probabilidade para Computação** (UNIVASF).

**Aluno:** Ícaro Rafael dos Santos Silva
**Professor:** Brauliro Gonçalves Leal
**Entrega:** 14/12/2026 — assunto `EPC::T2`

O trabalho compara os algoritmos de busca de padrões **Naive** e
**Boyer–Moore–Horspool (BMH)** em textos de 2 a 30 MB e modela, por correlação
e regressão linear, a relação entre o tamanho do texto e o tempo de busca.

**Repositório:** <https://github.com/ssantos-icaro/t2-epc-busca-padroes>  
**Relatório final (PDF):** [`relatorio/T2_Icaro_Rafael_EPC.pdf`](relatorio/T2_Icaro_Rafael_EPC.pdf)

## Estrutura

```
.
├── codigo/
│   ├── bench_busca.c           # gera os dados experimentais (C11, GCC/MinGW)
│   ├── analise.py              # análise estatística e figuras (Python)
│   └── gerar_tabelas_latex.py  # converte resultados/*.csv em tabelas LaTeX
├── dados/
│   ├── medicoes.csv            # 360 medições brutas (fonte primária)
│   └── metadados_benchmark.txt # ambiente, sementes e ordem dos ensaios
├── resultados/                 # tabelas e resumo gerados por analise.py
├── figuras/                    # figuras geradas por analise.py
└── relatorio/
    ├── relatorio.tex           # fonte LaTeX do relatório
    ├── relatorio.pdf           # compilado (15 páginas)
    ├── T2_Icaro_Rafael_EPC.pdf # cópia para entrega
    └── tabelas/                # trechos \input gerados por gerar_tabelas_latex.py
```

## Como reproduzir

Pré-requisitos: GCC (MinGW-w64 ou superior), Python 3.12+ com `numpy`,
`pandas`, `scipy` e `matplotlib`, e uma distribuição LaTeX com `pdflatex`
(MiKTeX ou TeX Live).

```powershell
# 1) gerar os dados (360 medições)
gcc -O2 -std=c11 -Wall -Wextra -o codigo/bench_busca.exe codigo/bench_busca.c
codigo/bench_busca.exe dados/medicoes.csv dados/metadados_benchmark.txt

# 2) análise estatística e figuras
python codigo/analise.py

# 3) tabelas LaTeX a partir dos resultados
python codigo/gerar_tabelas_latex.py

# 4) relatório em PDF (duas passagens)
cd relatorio
pdflatex relatorio.tex
pdflatex relatorio.tex
```

No MiKTeX recém-instalado, os pacotes ausentes são baixados automaticamente na
primeira compilação. O executável costuma ficar em
`%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe`.

## Delineamento

- **X:** tamanho do texto (MB) — 15 níveis, de 2 a 30 MB, passo de 2 MB.
- **Y:** tempo de busca (ms) — mediana de 12 repetições por nível e algoritmo.
- **Total:** 360 medições (15 × 12 × 2), com o mesmo texto para os dois algoritmos.
- **Padrão:** 16 bytes (`hntydpvfzlennnbu`), duas ocorrências plantadas por texto.
- **Controles:** aquecimento, ordem dos algoritmos alternada, níveis intercalados,
  processo em prioridade alta, contador de alta resolução do Windows (QPC).
- **Robustez:** mediana em vez de média (picos do sistema operacional), com os
  dados brutos preservados para auditoria e para a análise de falta de ajuste.

## Resultados principais

| Algoritmo | Modelo ajustado (ms) | R² | Vazão | IC 95% da inclinação |
|---|---|---|---|---|
| Naive | ŷ = −0,034490 + 1,004957·x | 0,999975 | ≈ 995 MB/s | [1,001956; 1,007958] |
| BMH | ŷ = 0,010148 + 0,243247·x | 0,999971 | ≈ 4.111 MB/s | [0,242457; 0,244037] |

A razão entre as inclinações é 4,131 (teste t de Welch: t = 530,28; p < 0,001).
Os diagnósticos (Shapiro–Wilk, Breusch–Pagan, Durbin–Watson, curvatura, falta de
ajuste, Cook, DFFITS e leave-one-out) não indicaram violações relevantes.

## Observações

- `codigo/analise.py` é a única fonte dos números do relatório: alterações nos
  dados exigem reexecutá-lo antes de `gerar_tabelas_latex.py`.
- As tabelas do relatório são geradas automaticamente; não edite
  `relatorio/tabelas/*.tex` à mão.
- As sementes do gerador estão fixas em `bench_busca.c`, portanto os dados são
  reproduzíveis byte a byte na mesma plataforma.
- Tempos absolutos dependem do hardware; a máquina usada (AMD Ryzen 5 5500,
  16 GiB, Windows 11) está registrada em `dados/metadados_benchmark.txt`.
