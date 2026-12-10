"""Teorias causais de janela >= 10 velas derivadas do experimento sim10.

Interface obrigatoria:
  THEORIES = {nome: funcao(df_features) -> pd.Series(+1 / -1 / 0)}

Onde:
  +1 = CALL (proxima vela M5 fecha acima da abertura)
  -1 = PUT  (proxima vela M5 fecha abaixo da abertura)
   0 = neutro / sem entrada

Causalidade estrita:
  Cada linha t de `df_features` (saida de `features.build_features`, opcionalmente
  enriquecida com colunas causais `taker_buy_base`, `num_trades`, `quote_volume`)
  representa uma vela M5 fechada. Nenhuma teoria acessa dados > t.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from sim10_common import add_sim10_window_features


def _ensure_sim10(df: pd.DataFrame) -> pd.DataFrame:
    """Garante colunas causais de janela 10+ velas sem alterar o DataFrame original."""
    if "w10_ret_atr" in df.columns and "candle_type" in df.columns and "vol_regime_id" in df.columns:
        return df
    return add_sim10_window_features(df, include_lags=False)


def _as_sig(call_mask: pd.Series | np.ndarray, put_mask: pd.Series | np.ndarray, index: pd.Index) -> pd.Series:
    c = pd.Series(call_mask, index=index).fillna(False).to_numpy(dtype=bool)
    p = pd.Series(put_mask, index=index).fillna(False).to_numpy(dtype=bool)
    out = np.where(c & ~p, 1, np.where(p & ~c, -1, 0)).astype(np.int8)
    return pd.Series(out, index=index, dtype=np.int8)


def _zero(df: pd.DataFrame) -> pd.Series:
    return pd.Series(0, index=df.index, dtype=np.int8)


def _utc_ts(df: pd.DataFrame) -> pd.Series:
    if "timestamp" in df.columns:
        return pd.to_datetime(df["timestamp"], utc=True)
    return pd.Series(pd.to_datetime(df.index, utc=True), index=df.index)


# =============================================================================
# FAMILIA A: ANATOMIA E FORMA DA JANELA DE 10 VELAS (t-9 .. t)
# =============================================================================

def s10_isolated_climax_low_eff_fade(df_features: pd.DataFrame) -> pd.Series:
    """Climax isolado na janela de 10 velas (sem cascata previa, baixa eficiencia previa) -> fade."""
    f = _ensure_sim10(df_features)
    climax_t = (f["w10_rng_mult10"] >= 2.0) & (f["body_ratio"] >= 0.50)
    isolated = (f["w10_climax_cnt"] <= 1) & (f["w10_doji_cnt"] <= 2)
    prior_chop = f["w10_efficiency"].shift(1).fillna(1.0) <= 0.40
    alive = f["vol_regime_id"] >= 1
    call = climax_t & isolated & prior_chop & alive & (f["close"] < f["open"])
    put = climax_t & isolated & prior_chop & alive & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_parabolic_blowoff_fade(df_features: pd.DataFrame) -> pd.Series:
    """Corrida parabolica em 10 velas (>= 3.2 ATR) acelerando nas 3 finais + fora de BB -> fade."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["body_ratio"] >= 0.35)
    call = (
        alive
        & (f["w10_ret_atr"] <= -3.2)
        & (f["w10_last3_ret_atr"] <= -1.8)
        & (f["bb_pos"] <= -0.05)
        & (f["close"] < f["open"])
    )
    put = (
        alive
        & (f["w10_ret_atr"] >= 3.2)
        & (f["w10_last3_ret_atr"] >= 1.8)
        & (f["bb_pos"] >= 1.05)
        & (f["close"] > f["open"])
    )
    return _as_sig(call, put, df_features.index)


def s10_curvature_exhaust_fade(df_features: pd.DataFrame) -> pd.Series:
    """Aceleracao de curvatura em 10 velas (2a derivada extrema + RSI7 extremo) -> fade."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["body_ratio"] >= 0.30)
    call = (
        alive
        & (f["w10_ret_atr"] <= -2.6)
        & (f["w10_curvature_atr"] <= -2.0)
        & (f["rsi_7"] <= 22.0)
        & (f["close"] < f["open"])
    )
    put = (
        alive
        & (f["w10_ret_atr"] >= 2.6)
        & (f["w10_curvature_atr"] >= 2.0)
        & (f["rsi_7"] >= 78.0)
        & (f["close"] > f["open"])
    )
    return _as_sig(call, put, df_features.index)


def s10_compress7_explode1_fade(df_features: pd.DataFrame) -> pd.Series:
    """Compressao nas 7 velas anteriores seguida de explosao isolada em t (>= 1.6x max9) -> fade."""
    f = _ensure_sim10(df_features)
    prev7_rng = f["range_vs_atr"].shift(1).rolling(7, min_periods=7).mean()
    compressed = (prev7_rng <= 0.90) & (f["w10_climax_cnt"] <= 1)
    explode = (f["range_vs_atr"] >= 1.90) & (f["w10_range_vs_max9"] >= 1.60) & (f["body_ratio"] >= 0.50)
    alive = f["vol_regime_id"] >= 1
    call = compressed & explode & alive & (f["close"] < f["open"])
    put = compressed & explode & alive & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_range9_false_break_fade(df_features: pd.DataFrame) -> pd.Series:
    """Fechamento fora do range das 9 velas anteriores com esticamento na EMA21 e RSI7 -> fade."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["body_ratio"] >= 0.45)
    call = (
        alive
        & (f["w10_close_outside_9"] < 0)
        & (f["dist_ema_21_atr"] <= -2.1)
        & (f["rsi_7"] <= 22.0)
    )
    put = (
        alive
        & (f["w10_close_outside_9"] > 0)
        & (f["dist_ema_21_atr"] >= 2.1)
        & (f["rsi_7"] >= 78.0)
    )
    return _as_sig(call, put, df_features.index)


def s10_range9_sweep_reject(df_features: pd.DataFrame) -> pd.Series:
    """Varredura (sweep) do topo/fundo das 9 velas anteriores com rejeicao de pavio >= 42%."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["range_vs_atr"] >= 1.0)
    call = alive & (f["w10_sweep_9"] > 0) & (f["lower_wick_ratio"] >= 0.42) & (f["rsi_14"] <= 42.0)
    put = alive & (f["w10_sweep_9"] < 0) & (f["upper_wick_ratio"] >= 0.42) & (f["rsi_14"] >= 58.0)
    return _as_sig(call, put, df_features.index)


def s10_linreg_slope_bb25_fade(df_features: pd.DataFrame) -> pd.Series:
    """Inclinacao OLS extrema nas 10 velas + fechamento alem da banda BB(20, 2.5) -> snapback."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["body_ratio"] >= 0.35)
    call = alive & (f["w10_slope_atr"] <= -0.35) & (f["bb_pos"] <= -0.125) & (f["close"] < f["open"])
    put = alive & (f["w10_slope_atr"] >= 0.35) & (f["bb_pos"] >= 1.125) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


# =============================================================================
# FAMILIA B: SEQUENCIAS DE TIPOLOGIA (MARKOV) + FILTRO DE JANELA DE 10 VELAS
# =============================================================================

def s10_markov_strong_climax_fade(df_features: pd.DataFrame) -> pd.Series:
    """Sequencia Markov STRONG/MARUBOZU -> CLIMAX com aceleracao de vol na janela 10v -> fade."""
    f = _ensure_sim10(df_features)
    ct = f["candle_type"]
    ct1 = ct.shift(1)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_vol_accel"] >= 1.25)
    # STRONG_BEAR(8)/MARU_BEAR(4) -> CLIMAX_BEAR(2) => CALL
    call = alive & (ct == 2) & ct1.isin([4, 8, 10]) & (f["w10_ret_atr"] <= -2.0)
    # STRONG_BULL(7)/MARU_BULL(3) -> CLIMAX_BULL(1) => PUT
    put = alive & (ct == 1) & ct1.isin([3, 7, 9]) & (f["w10_ret_atr"] >= 2.0)
    return _as_sig(call, put, df_features.index)


def s10_markov_double_impulse_fade(df_features: pd.DataFrame) -> pd.Series:
    """Duas velas fortes/marubozu/climax seguidas levando dist_ema21 >= 2.2 ATR -> exaustao."""
    f = _ensure_sim10(df_features)
    ct = f["candle_type"]
    ct1 = ct.shift(1)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1)
    bull_imp = ct.isin([1, 3, 7]) & ct1.isin([1, 3, 7])
    bear_imp = ct.isin([2, 4, 8]) & ct1.isin([2, 4, 8])
    call = alive & bear_imp & (f["dist_ema_21_atr"] <= -2.2) & (f["w10_ret_atr"] <= -2.5)
    put = alive & bull_imp & (f["dist_ema_21_atr"] >= 2.2) & (f["w10_ret_atr"] >= 2.5)
    return _as_sig(call, put, df_features.index)


def s10_streak4_imbalance_clean_fade(df_features: pd.DataFrame) -> pd.Series:
    """4+ velas mesma cor + desequilibrio >= 6 nas 10v + RSI7 extremo + sem cluster de doji."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["body_ratio"] >= 0.15)
    call = alive & (f["color_streak"] <= -4) & (f["w10_dir_balance"] <= -6) & (f["rsi_7"] <= 22.0)
    put = alive & (f["color_streak"] >= 4) & (f["w10_dir_balance"] >= 6) & (f["rsi_7"] >= 78.0)
    return _as_sig(call, put, df_features.index)


def s10_streak5_ema21_clean_fade(df_features: pd.DataFrame) -> pd.Series:
    """5+ velas consecutivas limpas com esticamento >= 1.8 ATR da EMA21 e volatilidade ativa."""
    f = _ensure_sim10(df_features)
    alive = (f["vol_regime_id"] >= 1) & (f["atr_rel_24"] >= 0.85) & (f["w10_doji_cnt"] == 0)
    call = alive & (f["color_streak"] <= -5) & (f["dist_ema_21_atr"] <= -1.8)
    put = alive & (f["color_streak"] >= 5) & (f["dist_ema_21_atr"] >= 1.8)
    return _as_sig(call, put, df_features.index)


# =============================================================================
# FAMILIA C: FILTROS DE REGIME DE 10-20 VELAS (CORRECOES CONTRASTIVAS)
# =============================================================================

def s10_ema21_stretch_vol_accel_fade(df_features: pd.DataFrame) -> pd.Series:
    """Esticamento EMA21 (>= 2.4 ATR) + RSI7 extremo + aceleracao vol 10v + sem dojis."""
    f = _ensure_sim10(df_features)
    filt = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1) & (f["w10_vol_accel"] >= 1.15) & (f["body_ratio"] >= 0.25)
    call = filt & (f["dist_ema_21_atr"] <= -2.4) & (f["rsi_7"] <= 20.0) & (f["close"] < f["open"])
    put = filt & (f["dist_ema_21_atr"] >= 2.4) & (f["rsi_7"] >= 80.0) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_bb25_no_doji_vol_spike_fade(df_features: pd.DataFrame) -> pd.Series:
    """BB(20, 2.5) snapback filtrado por janela 10v limpa (zero dojis, vol_accel >= 1.3)."""
    f = _ensure_sim10(df_features)
    filt = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] == 0) & (f["w10_vol_accel"] >= 1.30) & (f["body_ratio"] >= 0.40)
    call = filt & (f["bb_pos"] <= -0.125) & (f["close"] < f["open"])
    put = filt & (f["bb_pos"] >= 1.125) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_dual_w10_w20_stretch_fade(df_features: pd.DataFrame) -> pd.Series:
    """Duplo esticamento 10v (>= 2.8 ATR) e 20v (>= 4.0 ATR) + RSI14 extremo sem ADX explosivo."""
    f = _ensure_sim10(df_features)
    filt = (f["vol_regime_id"] >= 1) & (f["adx_14"] < 38.0) & (f["w10_doji_cnt"] <= 1)
    call = filt & (f["w10_ret_atr"] <= -2.8) & (f["w20_ret_atr"] <= -4.0) & (f["rsi_14"] <= 28.0) & (f["close"] < f["open"])
    put = filt & (f["w10_ret_atr"] >= 2.8) & (f["w20_ret_atr"] >= 4.0) & (f["rsi_14"] >= 72.0) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_chop10_bb_rsi_fade(df_features: pd.DataFrame) -> pd.Series:
    """Regime lateral nas 10 velas (eficiencia <= 0.38) + extremo BB(20,2) e RSI7 -> reversao."""
    f = _ensure_sim10(df_features)
    filt = (f["vol_regime_id"] >= 1) & (f["w10_efficiency"] <= 0.38) & (f["w10_doji_cnt"] <= 1) & (f["adx_14"] < 28.0)
    call = filt & (f["bb_pos"] <= 0.0) & (f["rsi_7"] <= 22.0) & (f["close"] < f["open"])
    put = filt & (f["bb_pos"] >= 1.0) & (f["rsi_7"] >= 78.0) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_hour_turn_w10_run_fade(df_features: pd.DataFrame) -> pd.Series:
    """Virada de hora cheia (:55 -> :00) apos corrida esticada em 10 velas (>= 2.2 ATR) -> fade."""
    f = _ensure_sim10(df_features)
    ts = _utc_ts(f)
    is_turn = ts.dt.minute == 55
    filt = is_turn & (f["vol_regime_id"] >= 1) & (f["body_ratio"] >= 0.30)
    call = filt & (f["w10_ret_atr"] <= -2.2) & (f["w10_last3_ret_atr"] <= -1.0)
    put = filt & (f["w10_ret_atr"] >= 2.2) & (f["w10_last3_ret_atr"] >= 1.0)
    return _as_sig(call, put, df_features.index)


def s10_pattern_accel3_climax_fade(df_features: pd.DataFrame) -> pd.Series:
    """Forma de 10 velas: aceleracao crescente nas 3 ultimas velas culminando em climax extremo."""
    f = _ensure_sim10(df_features)
    r0 = f["ret_1_atr"]
    r1 = r0.shift(1)
    r2 = r0.shift(2)
    alive = (f["vol_regime_id"] >= 1) & (f["w10_doji_cnt"] <= 1)
    call = (
        alive
        & (r2 < -0.3) & (r1 < r2) & (r0 < r1) & (r0 <= -1.4)
        & (f["bb_pos"] <= 0.0) & (f["w10_ret_atr"] <= -2.5)
    )
    put = (
        alive
        & (r2 > 0.3) & (r1 > r2) & (r0 > r1) & (r0 >= 1.4)
        & (f["bb_pos"] >= 1.0) & (f["w10_ret_atr"] >= 2.5)
    )
    return _as_sig(call, put, df_features.index)


# =============================================================================
# FAMILIA D: ORDER FLOW TAKER DE 10 VELAS (CRIPTO) & CONTINUIDADE HONESTA
# =============================================================================

def s10_cvd10_taker_exhaust_fade(df_features: pd.DataFrame) -> pd.Series:
    """Exaustao de fluxo agressor em 10 velas (CVD10 extremo + vol_z24 >= 1.2 + esticamento)."""
    f = _ensure_sim10(df_features)
    if "cvd_10" not in f.columns or "taker_buy_ratio" not in f.columns:
        return _zero(df_features)
    filt = (f["vol_regime_id"] >= 1) & (f["vol_z24"] >= 1.2) & (f["body_ratio"] >= 0.40)
    call = filt & (f["cvd_10"] <= -2.2) & (f["taker_buy_ratio"] <= 0.34) & (f["w10_ret_atr"] <= -2.4) & (f["close"] < f["open"])
    put = filt & (f["cvd_10"] >= 2.2) & (f["taker_buy_ratio"] >= 0.66) & (f["w10_ret_atr"] >= 2.4) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_whale_size_climax_fade(df_features: pd.DataFrame) -> pd.Series:
    """Climax de 10 velas acompanhado de pico no tamanho medio de trade (avg_trade_size_z24 >= 1.5)."""
    f = _ensure_sim10(df_features)
    if "avg_trade_size_z24" not in f.columns:
        return _zero(df_features)
    climax = (f["w10_rng_mult10"] >= 1.8) & (f["body_ratio"] >= 0.45) & (f["avg_trade_size_z24"] >= 1.5)
    call = climax & (f["dist_ema_21_atr"] <= -1.8) & (f["close"] < f["open"])
    put = climax & (f["dist_ema_21_atr"] >= 1.8) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_trend10_pullback_cont(df_features: pd.DataFrame) -> pd.Series:
    """Teste honesto de continuidade: tendencia reta em 10v (eficiencia >= 0.55) + micro pullback."""
    f = _ensure_sim10(df_features)
    up_mtf = (f["m15_trend"] == 1) & (f["h1_trend"] == 1) & (f["adx_14"] >= 22.0)
    dn_mtf = (f["m15_trend"] == 0) & (f["h1_trend"] == 0) & (f["adx_14"] >= 22.0)
    small_pb = (f["body_ratio"] >= 0.15) & (f["body_ratio"] <= 0.50) & (f["range_vs_atr"] <= 1.2)
    call = up_mtf & (f["w10_efficiency"] >= 0.55) & (f["w10_ret_atr"] >= 1.8) & small_pb & (f["close"] < f["open"])
    put = dn_mtf & (f["w10_efficiency"] >= 0.55) & (f["w10_ret_atr"] <= -1.8) & small_pb & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


def s10_confluence_fade_2of5(df_features: pd.DataFrame) -> pd.Series:
    """Confluencia causal de >= 2 gatilhos ortogonais de 10 velas sem conflito."""
    f = _ensure_sim10(df_features)
    s1 = s10_isolated_climax_low_eff_fade(f).to_numpy(dtype=np.int16)
    s2 = s10_ema21_stretch_vol_accel_fade(f).to_numpy(dtype=np.int16)
    s3 = s10_streak4_imbalance_clean_fade(f).to_numpy(dtype=np.int16)
    s4 = s10_curvature_exhaust_fade(f).to_numpy(dtype=np.int16)
    s5 = s10_bb25_no_doji_vol_spike_fade(f).to_numpy(dtype=np.int16)
    pos = (s1 > 0).astype(np.int16) + (s2 > 0).astype(np.int16) + (s3 > 0).astype(np.int16) + (s4 > 0).astype(np.int16) + (s5 > 0).astype(np.int16)
    neg = (s1 < 0).astype(np.int16) + (s2 < 0).astype(np.int16) + (s3 < 0).astype(np.int16) + (s4 < 0).astype(np.int16) + (s5 < 0).astype(np.int16)
    out = np.where((pos >= 2) & (neg == 0), 1, np.where((neg >= 2) & (pos == 0), -1, 0)).astype(np.int8)
    return pd.Series(out, index=df_features.index, dtype=np.int8)


def s10_climax_errfilt_stretch_fade(df_features: pd.DataFrame) -> pd.Series:
    """Climax 10v corrigido pela forense de erros: exige esticamento 3v+10v, eficiencia >= 0.15 e vol ativa."""
    f = _ensure_sim10(df_features)
    climax = (f["w10_rng_mult10"] >= 1.8) & (f["body_ratio"] >= 0.50)
    filt = (f["w10_efficiency"] >= 0.15) & (f["atr_rel_24"] >= 0.95) & (f["w10_doji_cnt"] <= 1) & (f["vol_regime_id"] >= 1)
    call = climax & filt & (f["w10_last3_ret_atr"] <= -1.5) & (f["w10_ret_atr"] <= -1.8) & (f["close"] < f["open"])
    put = climax & filt & (f["w10_last3_ret_atr"] >= 1.5) & (f["w10_ret_atr"] >= 1.8) & (f["close"] > f["open"])
    return _as_sig(call, put, df_features.index)


THEORIES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "s10_climax_errfilt_stretch_fade": s10_climax_errfilt_stretch_fade,
    "s10_isolated_climax_low_eff_fade": s10_isolated_climax_low_eff_fade,
    "s10_parabolic_blowoff_fade": s10_parabolic_blowoff_fade,
    "s10_curvature_exhaust_fade": s10_curvature_exhaust_fade,
    "s10_compress7_explode1_fade": s10_compress7_explode1_fade,
    "s10_range9_false_break_fade": s10_range9_false_break_fade,
    "s10_range9_sweep_reject": s10_range9_sweep_reject,
    "s10_linreg_slope_bb25_fade": s10_linreg_slope_bb25_fade,
    "s10_markov_strong_climax_fade": s10_markov_strong_climax_fade,
    "s10_markov_double_impulse_fade": s10_markov_double_impulse_fade,
    "s10_streak4_imbalance_clean_fade": s10_streak4_imbalance_clean_fade,
    "s10_streak5_ema21_clean_fade": s10_streak5_ema21_clean_fade,
    "s10_ema21_stretch_vol_accel_fade": s10_ema21_stretch_vol_accel_fade,
    "s10_bb25_no_doji_vol_spike_fade": s10_bb25_no_doji_vol_spike_fade,
    "s10_dual_w10_w20_stretch_fade": s10_dual_w10_w20_stretch_fade,
    "s10_chop10_bb_rsi_fade": s10_chop10_bb_rsi_fade,
    "s10_hour_turn_w10_run_fade": s10_hour_turn_w10_run_fade,
    "s10_pattern_accel3_climax_fade": s10_pattern_accel3_climax_fade,
    "s10_cvd10_taker_exhaust_fade": s10_cvd10_taker_exhaust_fade,
    "s10_whale_size_climax_fade": s10_whale_size_climax_fade,
    "s10_trend10_pullback_cont": s10_trend10_pullback_cont,
    "s10_confluence_fade_2of5": s10_confluence_fade_2of5,
}


def signals(df_features: pd.DataFrame) -> pd.DataFrame:
    """Executa todas as teorias sim10 sobre df_features (calcula features 10v uma unica vez)."""
    f = _ensure_sim10(df_features)
    cols = {name: fn(f).astype(np.int8).to_numpy() for name, fn in THEORIES.items()}
    return pd.DataFrame(cols, index=df_features.index)
