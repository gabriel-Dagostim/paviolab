"""Gera as figuras do README a partir dos agregados em data/ (reprodutivel, sem dados brutos).

Uso: python analysis/make_figures.py   ->  figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# paleta de referencia (validada: faixa de luminosidade, croma, separacao para daltonismo e contraste)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2 = "#2a78d6", "#eb6834"
BREAKEVEN = 1 / 1.86  # opcao digital com payout de 86%: precisa acertar 53,76% para empatar

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def pct_axis(ax, lo, hi):
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}"))


def breakeven(ax, xmax_label=True):
    ax.axhline(BREAKEVEN, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    if xmax_label:
        ax.text(1.0, BREAKEVEN, "  equilíbrio 53,8%", transform=ax.get_yaxis_transform(), va="center", ha="left",
                color=INK2, fontsize=9)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def fig_confluencia():
    d = pd.read_csv(DATA / "confluencia_por_vela.csv")
    order = ["1", "2", "3", "4+"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(order))
    for i, (per, col) in enumerate((("jun-ago (escolha)", S1), ("set-nov (teste)", S2))):
        g = d[d["periodo"] == per].set_index("teorias").reindex(order)
        bars = ax.bar(x + (i - 0.5) * 0.36, g["acerto"], width=0.34, color=col, label=per, zorder=2)
        for b, v in zip(bars, g["acerto"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.1%}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    breakeven(ax)
    ax.set_xticks(x, [f"{o} teoria{'s' if o != '1' else ''}" for o in order])
    pct_axis(ax, 0.50, 0.59)
    ax.set_ylabel("acerto por vela-sinal (entrada +2 s)")
    ax.set_title("Quanto mais teorias concordam, maior o acerto")
    ax.legend(loc="upper left")
    save(fig, "01_confluencia.png")


def fig_horario():
    d = pd.read_csv(DATA / "acerto_por_horario_utc.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    hrs = sorted(d["hora_utc"].unique())
    x = np.arange(len(hrs))
    ax.axvspan(hrs.index(12) - 0.5, hrs.index(12) + 0.5, color=GRID, alpha=0.6, zorder=0)
    ax.text(hrs.index(12), 0.595, "bloqueado\n(abertura EUA + dados macro)", ha="center", va="top", fontsize=8.5, color=INK2)
    for i, (per, col) in enumerate((("jun-ago (escolha)", S1), ("set-nov (teste)", S2))):
        g = d[d["periodo"] == per].set_index("hora_utc").reindex(hrs)
        ax.bar(x + (i - 0.5) * 0.36, g["acerto"], width=0.34, color=col, label=per, zorder=2)
    breakeven(ax)
    ax.set_xticks(x, [f"{h:02d}-{h + 3:02d}h" for h in hrs])
    pct_axis(ax, 0.48, 0.60)
    ax.set_xlabel("horário UTC da vela-sinal")
    ax.set_ylabel("acerto (entrada +2 s)")
    ax.set_title("Janela 12-15 UTC fica abaixo do equilíbrio nos dois períodos", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "02_horario.png")


def fig_latencia():
    d = pd.read_csv(DATA / "acerto_por_atraso_de_entrada.csv").sort_values("atraso_s")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(d["atraso_s"], d["acerto"], color=S1, lw=2, marker="o", ms=7, mec=SURFACE, mew=2, zorder=3)
    for _, r in d[d["atraso_s"].isin([0, 10, 30, 60, 90])].iterrows():
        ax.text(r["atraso_s"], r["acerto"] + 0.0015, f"{r['acerto']:.1%}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    breakeven(ax)
    ax.set_xlabel("segundos de atraso na entrada após o fechamento da vela")
    ax.set_ylabel("acerto")
    pct_axis(ax, min(0.52, d["acerto"].min() - 0.01), d["acerto"].max() + 0.012)
    ax.set_title("Acerto estável até ~10 s de atraso e depois cai")
    save(fig, "03_latencia.png")


def fig_replay():
    d = pd.read_csv(DATA / "replay_ajuste_diario.csv")
    g = d[d["janela"] == "janela_7d"].copy()
    nomes = {"A_fixo": "cálculo fixo", "B_balde": "só ativo/horário\nque acertou na semana", "C_regra": "melhor regra\nescolhida todo dia",
             "D_limiar": "limiar do modelo\najustado todo dia", "E_balde+limiar": "balde + limiar"}
    g["nome"] = g["metodo"].map(nomes)
    g = g.sort_values("lucro_u", ascending=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bars = ax.barh(g["nome"], g["lucro_u"], color=[S1 if m == "A_fixo" else AXIS for m in g["metodo"]], height=0.55, zorder=2)
    for b, v, a in zip(bars, g["lucro_u"], g["acerto"]):
        ax.text(v + 3, b.get_y() + b.get_height() / 2, f"+{v:.0f} u  ({a:.1%})", va="center", fontsize=9, color=INK2)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("lucro em unidades de aposta (52 dias fora da amostra)")
    ax.set_xlim(0, g["lucro_u"].max() * 1.35)
    ax.set_title("Micro-ajuste diário perde para o cálculo fixo")
    save(fig, "04_replay_ajuste_diario.png")


def fig_ao_vivo():
    d = pd.read_csv(DATA / "operacao_demo_ao_vivo.csv")
    d = d[d["resultado"].isin(["WIN", "LOSS"])].reset_index(drop=True)
    d["acum"] = d["pnl"].astype(float).cumsum()
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.plot(np.arange(1, len(d) + 1), d["acum"], color=S1, lw=2, zorder=3)
    ax.axhline(0, color=AXIS, lw=1)
    w = (d["resultado"] == "WIN").sum()
    ax.text(0.99, 0.04, f"{len(d)} trades  ·  {w} ganhos ({w / len(d):.1%})  ·  resultado {d['acum'].iloc[-1]:+.2f} USD",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=9.5, color=INK2)
    ax.set_xlabel("trade nº (conta demo, 27/11 a 10/12/2026)")
    ax.set_ylabel("resultado acumulado (USD)")
    ax.set_title("Operação ao vivo em conta demo")
    save(fig, "05_operacao_ao_vivo.png")


if __name__ == "__main__":
    fig_confluencia(); fig_horario(); fig_latencia(); fig_replay(); fig_ao_vivo()
    print("figuras:", sorted(p.name for p in FIG.iterdir()))
