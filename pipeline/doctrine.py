"""Doutrina de confluencia (410 videos + 9 docs + sequencias OOS) em regras causais M5.

Cada linha de `build_features` representa uma vela M5 FECHADA (disponivel apos o fechamento).
`doctrine_signals` olha apenas a vela fechada e o passado; a operacao e na vela SEGUINTE.

Principio central dos videos/docs: padrao de vela ISOLADO nao tem edge. So vale com contexto:
extremo (Bollinger / S-R / RSI), alinhamento M15/H1, ou climax de volatilidade.

Gatilhos (a) de price-action:
  CLIMAX      vela com range > 1.8x a media das 20 anteriores e corpo >= 50% -> reversao (fade)
  PIN_EXT     pin bar / martelo / estrela cadente EM extremo (banda BB, S/R a <= 0.35 ATR, ou RSI extremo)
  ENGULF_TR   engolfo alinhado com tendencia M15 e H1
  ENGULF_EXT  engolfo contra o movimento curto, mas tocando a banda de Bollinger externa
  EXHAUST     4+ velas da mesma cor com RSI14 extremo (>=70 / <=30) -> reversao
  BB_PULLBACK tendencia M15+H1, vela toca a media central do Bollinger e fecha a favor

Travas:
  - Contra M15+H1 com ADX > 30 so passa CLIMAX com range > 2.2x (licao demo_0001).
  - Doji (corpo <= 10%) nao gera sinal (exceto pin, que por definicao tem corpo pequeno).
  - Volatilidade morta (ATR% abaixo do percentil 15 das ultimas 288 velas) -> sem sinal.
  - Sinais nas duas direcoes ao mesmo tempo -> conflito -> sem sinal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRIGGERS = ("CLIMAX", "PIN_EXT", "ENGULF_TR", "ENGULF_EXT", "EXHAUST", "BB_PULLBACK")


def _streak(direction: pd.Series) -> pd.Series:
    d = np.sign(direction.fillna(0).to_numpy())
    out = np.zeros(len(d))
    for i in range(len(d)):
        if d[i] == 0:
            out[i] = 0
        elif i > 0 and np.sign(out[i - 1]) == d[i]:
            out[i] = out[i - 1] + d[i]
        else:
            out[i] = d[i]
    return pd.Series(out, index=direction.index)


def doctrine_signals(f: pd.DataFrame) -> pd.DataFrame:
    """Recebe a saida de features.build_features (uma serie, ordenada). Retorna colunas doc_*."""
    o, h, l, c = f["open"], f["high"], f["low"], f["close"]
    rng = (h - l).replace(0, np.nan)
    body_ratio = f["body_ratio"]
    upper_r, lower_r = f["upper_wick_ratio"], f["lower_wick_ratio"]
    green, red = c > o, c < o
    atr = f["atr_14"].replace(0, np.nan)
    rsi14 = f["rsi_14"]
    adx = f["adx_14"].fillna(0)
    m15, h1 = f["m15_trend"], f["h1_trend"]
    up_mtf = (m15 == 1) & (h1 == 1)
    dn_mtf = (m15 == 0) & (h1 == 0)

    avg_rng_prev = (h - l).shift(1).rolling(20, min_periods=12).mean()
    rng_mult = (h - l) / avg_rng_prev.replace(0, np.nan)

    bb_up, bb_lo, bb_mid = f["bb_upper_20_2"], f["bb_lower_20_2"], f["bb_mid"]
    sup_d = f.get("support_dist_atr_24", pd.Series(np.nan, index=f.index))
    res_d = f.get("resistance_dist_atr_24", pd.Series(np.nan, index=f.index))
    at_low_ext = (l <= bb_lo) | (sup_d <= 0.35) | (rsi14 <= 32)
    at_high_ext = (h >= bb_up) | (res_d <= 0.35) | (rsi14 >= 68)

    streak = _streak(f["direction"])

    sig = pd.DataFrame(index=f.index)
    sig["doc_rng_mult"] = rng_mult
    sig["doc_streak"] = streak

    # (1) Climax -> fade
    climax = (rng_mult >= 1.8) & (body_ratio >= 0.5)
    sig["CLIMAX_call"] = climax & red
    sig["CLIMAX_put"] = climax & green

    # (2) Pin bar / martelo / estrela cadente em extremo
    pin_bull = (lower_r >= 0.55) & (upper_r <= 0.2) & (body_ratio <= 0.35)
    pin_bear = (upper_r >= 0.55) & (lower_r <= 0.2) & (body_ratio <= 0.35)
    sig["PIN_EXT_call"] = pin_bull & at_low_ext
    sig["PIN_EXT_put"] = pin_bear & at_high_ext

    # (3) Engolfo alinhado a M15/H1, ou engolfo de reversao na banda externa
    bull_eng = f["bullish_engulfing"].astype(bool)
    bear_eng = f["bearish_engulfing"].astype(bool)
    sig["ENGULF_TR_call"] = bull_eng & up_mtf & (body_ratio >= 0.5)
    sig["ENGULF_TR_put"] = bear_eng & dn_mtf & (body_ratio >= 0.5)
    touched_lo = (l <= bb_lo) | (l.shift(1) <= bb_lo.shift(1))
    touched_hi = (h >= bb_up) | (h.shift(1) >= bb_up.shift(1))
    sig["ENGULF_EXT_call"] = bull_eng & touched_lo
    sig["ENGULF_EXT_put"] = bear_eng & touched_hi

    # (4) Exaustao: 4+ velas mesma cor + RSI extremo -> fade
    sig["EXHAUST_call"] = (streak <= -4) & (rsi14 <= 30)
    sig["EXHAUST_put"] = (streak >= 4) & (rsi14 >= 70)

    # (5) Pullback na media central do Bollinger a favor da tendencia
    sig["BB_PULLBACK_call"] = up_mtf & (adx >= 20) & (l <= bb_mid) & (c > bb_mid) & green & (c.shift(1) > bb_mid.shift(1))
    sig["BB_PULLBACK_put"] = dn_mtf & (adx >= 20) & (h >= bb_mid) & (c < bb_mid) & red & (c.shift(1) < bb_mid.shift(1))

    # Travas ------------------------------------------------------------------
    doji = body_ratio <= 0.10
    for t in ("CLIMAX", "ENGULF_TR", "ENGULF_EXT", "EXHAUST", "BB_PULLBACK"):
        sig[f"{t}_call"] &= ~doji
        sig[f"{t}_put"] &= ~doji

    strong_up = up_mtf & (adx > 30)
    strong_dn = dn_mtf & (adx > 30)
    extreme_climax = rng_mult >= 2.2
    for t in TRIGGERS:
        if t == "CLIMAX":
            sig[f"{t}_put"] &= ~(strong_up & ~extreme_climax)
            sig[f"{t}_call"] &= ~(strong_dn & ~extreme_climax)
        else:
            sig[f"{t}_put"] &= ~strong_up
            sig[f"{t}_call"] &= ~strong_dn

    atr_pct = f["atr_pct"]
    dead = atr_pct < atr_pct.rolling(288, min_periods=100).quantile(0.15)
    for t in TRIGGERS:
        sig[f"{t}_call"] = sig[f"{t}_call"].fillna(False).astype(bool) & ~dead.fillna(False)
        sig[f"{t}_put"] = sig[f"{t}_put"].fillna(False).astype(bool) & ~dead.fillna(False)

    call_n = sum(sig[f"{t}_call"].astype(int) for t in TRIGGERS)
    put_n = sum(sig[f"{t}_put"].astype(int) for t in TRIGGERS)
    sig["doc_call_n"] = call_n
    sig["doc_put_n"] = put_n
    conflict = (call_n > 0) & (put_n > 0)
    sig["doc_dir"] = np.where(conflict, 0, np.where(call_n > 0, 1, np.where(put_n > 0, -1, 0)))
    sig["doc_n"] = np.where(sig["doc_dir"] == 1, call_n, np.where(sig["doc_dir"] == -1, put_n, 0))
    # Tag principal (primeiro gatilho ativo na ordem de prioridade)
    tags = np.full(len(sig), "", dtype=object)
    for t in reversed(TRIGGERS):
        m = ((sig["doc_dir"] == 1) & sig[f"{t}_call"]) | ((sig["doc_dir"] == -1) & sig[f"{t}_put"])
        tags = np.where(m.to_numpy(), t, tags)
    sig["doc_tag"] = tags
    # Alinhamento da direcao do sinal com M15/H1 (+1 a favor, -1 contra, 0 misto)
    sig["doc_mtf_align"] = np.where(sig["doc_dir"] == 1, up_mtf.astype(int) - dn_mtf.astype(int),
                                    np.where(sig["doc_dir"] == -1, dn_mtf.astype(int) - up_mtf.astype(int), 0))
    return sig


def describe_last(f: pd.DataFrame) -> dict:
    """Resumo da ultima vela fechada para uso ao vivo."""
    sig = doctrine_signals(f)
    last = sig.iloc[-1]
    active = [f"{t}_{'call' if s == 'call' else 'put'}" for t in TRIGGERS for s in ("call", "put") if bool(last[f"{t}_{s}"])]
    d = int(last["doc_dir"])
    return {
        "dir": "CALL" if d == 1 else ("PUT" if d == -1 else None),
        "tag": str(last["doc_tag"]) or None,
        "n": int(last["doc_n"]),
        "active": active,
        "rng_mult": None if pd.isna(last["doc_rng_mult"]) else round(float(last["doc_rng_mult"]), 2),
        "streak": int(last["doc_streak"]),
        "mtf_align": int(last["doc_mtf_align"]),
    }
