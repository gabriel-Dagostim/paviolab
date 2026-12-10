"""Laboratorio de Teorias de Mercado M5 (Antigravity).

40 teorias causais para prever a proxima vela M5 (abertura -> fechamento):
  +1 = CALL (close[t+1] > open[t+1])
  -1 = PUT  (close[t+1] < open[t+1])
   0 = neutro / sem operacao

Garantia estrita de causalidade:
  Cada linha t de `df_features` (saida de `features.build_features`, opcionalmente
  enriquecida com colunas causais de order flow, derivativos, macro e cross-asset)
  representa uma vela M5 ja FECHADA. Nenhuma teoria acessa dados > t.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def _zero(df: pd.DataFrame) -> pd.Series:
    return pd.Series(0, index=df.index, dtype=np.int8)


def _as_sig(call_mask: pd.Series, put_mask: pd.Series, index: pd.Index) -> pd.Series:
    c = pd.Series(call_mask, index=index).fillna(False).to_numpy(dtype=bool)
    p = pd.Series(put_mask, index=index).fillna(False).to_numpy(dtype=bool)
    out = np.where(c & ~p, 1, np.where(p & ~c, -1, 0)).astype(np.int8)
    return pd.Series(out, index=index, dtype=np.int8)


def _streak(direction: pd.Series) -> pd.Series:
    d = np.sign(direction.fillna(0).to_numpy(dtype=float))
    out = np.zeros(len(d), dtype=np.int32)
    for i in range(len(d)):
        if d[i] == 0:
            out[i] = 0
        elif i > 0 and np.sign(out[i - 1]) == d[i]:
            out[i] = out[i - 1] + int(d[i])
        else:
            out[i] = int(d[i])
    return pd.Series(out, index=direction.index)


def _utc_ts(df: pd.DataFrame) -> pd.Series:
    if "timestamp" in df.columns:
        return pd.to_datetime(df["timestamp"], utc=True)
    return pd.Series(pd.to_datetime(df.index, utc=True), index=df.index)


def _valid_atr(df: pd.DataFrame) -> pd.Series:
    return df["atr_14"].replace(0, np.nan)


def _not_dead_vol(df: pd.DataFrame) -> pd.Series:
    atr_pct = df["atr_pct"]
    q15 = atr_pct.rolling(288, min_periods=72).quantile(0.15)
    return (atr_pct >= q15).fillna(True)


# =============================================================================
# FAMILIA 1: PRICE ACTION & ANATOMIA DE VELAS (VIDEOS / SMC)
# =============================================================================

def pa_climax_fade(df: pd.DataFrame) -> pd.Series:
    """Vela climax (range >= 2.0x media 20 anteriores, corpo >= 50%) -> fade."""
    rng = df["high"] - df["low"]
    avg_rng = rng.shift(1).rolling(20, min_periods=12).mean().replace(0, np.nan)
    mult = rng / avg_rng
    body_r = df["body_ratio"]
    adx = df["adx_14"].fillna(0)
    up_mtf = (df["m15_trend"] == 1) & (df["h1_trend"] == 1)
    dn_mtf = (df["m15_trend"] == 0) & (df["h1_trend"] == 0)
    climax = (mult >= 2.0) & (body_r >= 0.50) & _not_dead_vol(df)
    strong_up = up_mtf & (adx > 32) & (mult < 2.5)
    strong_dn = dn_mtf & (adx > 32) & (mult < 2.5)
    call = climax & (df["close"] < df["open"]) & ~strong_dn
    put = climax & (df["close"] > df["open"]) & ~strong_up
    return _as_sig(call, put, df.index)


def pa_small_to_climax_fade(df: pd.DataFrame) -> pd.Series:
    """Compressao seguida de explosao (SMALL -> CLIMAX) -> reversao imediata."""
    atr = _valid_atr(df)
    rng = df["high"] - df["low"]
    prev_small = (rng.shift(1) <= 0.75 * atr.shift(1))
    climax = (rng >= 1.8 * atr) & (df["body_ratio"] >= 0.50)
    call = prev_small & climax & (df["close"] < df["open"])
    put = prev_small & climax & (df["close"] > df["open"])
    return _as_sig(call, put, df.index)


def pa_pin_bar_sr_reversal(df: pd.DataFrame) -> pd.Series:
    """Pin bar / martelo / estrela cadente em suporte/resistencia ou banda BB."""
    pin_bull = (df["lower_wick_ratio"] >= 0.55) & (df["upper_wick_ratio"] <= 0.20) & (df["body_ratio"] <= 0.35)
    pin_bear = (df["upper_wick_ratio"] >= 0.55) & (df["lower_wick_ratio"] <= 0.20) & (df["body_ratio"] <= 0.35)
    at_low = (df["low"] <= df["bb_lower_20_2"]) | (df["support_dist_atr_24"] <= 0.35) | (df["support_dist_atr_72"] <= 0.35)
    at_high = (df["high"] >= df["bb_upper_20_2"]) | (df["resistance_dist_atr_24"] <= 0.35) | (df["resistance_dist_atr_72"] <= 0.35)
    alive = _not_dead_vol(df)
    return _as_sig(pin_bull & at_low & alive, pin_bear & at_high & alive, df.index)


def pa_engulfing_mtf_trend(df: pd.DataFrame) -> pd.Series:
    """Engolfo com corpo forte alinhado a tendencia M15 + H1 e ADX >= 18."""
    up_mtf = (df["m15_trend"] == 1) & (df["h1_trend"] == 1)
    dn_mtf = (df["m15_trend"] == 0) & (df["h1_trend"] == 0)
    adx_ok = df["adx_14"] >= 18
    body_ok = df["body_ratio"] >= 0.50
    call = df["bullish_engulfing"].astype(bool) & up_mtf & adx_ok & body_ok
    put = df["bearish_engulfing"].astype(bool) & dn_mtf & adx_ok & body_ok
    return _as_sig(call, put, df.index)


def pa_engulfing_bb_reversal(df: pd.DataFrame) -> pd.Series:
    """Engolfo de reversao tocando banda externa de Bollinger com RSI esticado."""
    touched_lo = (df["low"] <= df["bb_lower_20_2"]) | (df["low"].shift(1) <= df["bb_lower_20_2"].shift(1))
    touched_hi = (df["high"] >= df["bb_upper_20_2"]) | (df["high"].shift(1) >= df["bb_upper_20_2"].shift(1))
    call = df["bullish_engulfing"].astype(bool) & touched_lo & (df["rsi_14"] <= 42)
    put = df["bearish_engulfing"].astype(bool) & touched_hi & (df["rsi_14"] >= 58)
    return _as_sig(call, put, df.index)


def pa_morning_evening_star_ext(df: pd.DataFrame) -> pd.Series:
    """Padrao de 3 velas Morning/Evening Star em extremo de BB ou S/R."""
    at_low = (df["low"].shift(1) <= df["bb_lower_20_2"].shift(1)) | (df["support_dist_atr_24"] <= 0.50) | (df["rsi_14"].shift(1) <= 35)
    at_high = (df["high"].shift(1) >= df["bb_upper_20_2"].shift(1)) | (df["resistance_dist_atr_24"] <= 0.50) | (df["rsi_14"].shift(1) >= 65)
    call = df["morning_star"].astype(bool) & at_low
    put = df["evening_star"].astype(bool) & at_high
    return _as_sig(call, put, df.index)


def pa_liquidity_sweep_fakeout(df: pd.DataFrame) -> pd.Series:
    """SMC liquidity sweep: rompe topo/fundo de 24 velas mas fecha de volta com pavio >= 40%."""
    prev_hi = df["high"].shift(1).rolling(24, min_periods=20).max()
    prev_lo = df["low"].shift(1).rolling(24, min_periods=20).min()
    sweep_hi = (df["high"] > prev_hi) & (df["close"] < prev_hi) & (df["upper_wick_ratio"] >= 0.40)
    sweep_lo = (df["low"] < prev_lo) & (df["close"] > prev_lo) & (df["lower_wick_ratio"] >= 0.40)
    alive = _not_dead_vol(df)
    return _as_sig(sweep_lo & alive, sweep_hi & alive, df.index)


# =============================================================================
# FAMILIA 2: REVERSAO A MEDIA & OSCILADORES
# =============================================================================

def mr_bb_rsi_extreme(df: pd.DataFrame) -> pd.Series:
    """Fechamento fora da banda BB(20,2) + RSI14 extremo (<=28/>=72) sem tendencia extrema."""
    adx_ok = df["adx_14"] < 30
    call = (df["close"] < df["bb_lower_20_2"]) & (df["rsi_14"] <= 28) & adx_ok
    put = (df["close"] > df["bb_upper_20_2"]) & (df["rsi_14"] >= 72) & adx_ok
    return _as_sig(call, put, df.index)


def mr_bb25_snapback(df: pd.DataFrame) -> pd.Series:
    """Snapback apos fechamento alem de 2.5 desvios-padrao da media de 20 velas."""
    call = (df["close"] < df["bb_lower_20_25"]) & (df["close"] < df["open"])
    put = (df["close"] > df["bb_upper_20_25"]) & (df["close"] > df["open"])
    return _as_sig(call, put, df.index)


def mr_zscore_return_fade(df: pd.DataFrame) -> pd.Series:
    """Retorno de 1 vela alem de +/- 2.2 desvios causais (janela 48) -> fade."""
    ret = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    mu = ret.shift(1).rolling(48, min_periods=24).mean()
    sd = ret.shift(1).rolling(48, min_periods=24).std().replace(0, np.nan)
    z = (ret - mu) / sd
    call = (z <= -2.2) & (df["body_ratio"] >= 0.45)
    put = (z >= 2.2) & (df["body_ratio"] >= 0.45)
    return _as_sig(call, put, df.index)


def mr_ema21_overextension(df: pd.DataFrame) -> pd.Series:
    """Preco esticado >= 2.5 ATR longe da EMA21 com RSI7 extremo -> retorno a media."""
    d21 = df["dist_ema_21_atr"]
    call = (d21 <= -2.5) & (df["rsi_7"] <= 20) & (df["close"] < df["open"])
    put = (d21 >= 2.5) & (df["rsi_7"] >= 80) & (df["close"] > df["open"])
    return _as_sig(call, put, df.index)


def mr_cci_stoch_double_extreme(df: pd.DataFrame) -> pd.Series:
    """Duplo extremo CCI14 + Estocastico K com fechamento rejeitando extremo absoluto."""
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng
    call = (df["cci_14"] <= -160) & (df["stoch_k"] <= 18) & (close_pos >= 0.25)
    put = (df["cci_14"] >= 160) & (df["stoch_k"] >= 82) & (close_pos <= 0.75)
    return _as_sig(call, put, df.index)


def mr_streak_exhaustion_4(df: pd.DataFrame) -> pd.Series:
    """4+ velas consecutivas da mesma cor com RSI7 extremo -> exaustao."""
    st = _streak(df["direction"])
    call = (st <= -4) & (df["rsi_7"] <= 22) & (df["body_ratio"] > 0.10)
    put = (st >= 4) & (df["rsi_7"] >= 78) & (df["body_ratio"] > 0.10)
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 3: MOMENTUM, TENDENCIA & PULLBACKS
# =============================================================================

def mom_mtf_ema_pullback(df: pd.DataFrame) -> pd.Series:
    """Pullback na EMA21 em tendencia forte alinhada (EMA9/21/50 + M15 + H1)."""
    up = (df["ema_9"] > df["ema_21"]) & (df["ema_21"] > df["ema_50"]) & (df["m15_trend"] == 1) & (df["h1_trend"] == 1)
    dn = (df["ema_9"] < df["ema_21"]) & (df["ema_21"] < df["ema_50"]) & (df["m15_trend"] == 0) & (df["h1_trend"] == 0)
    adx_ok = df["adx_14"] >= 20
    call = up & adx_ok & (df["low"] <= df["ema_21"]) & (df["close"] > df["ema_21"]) & (df["close"] > df["open"])
    put = dn & adx_ok & (df["high"] >= df["ema_21"]) & (df["close"] < df["ema_21"]) & (df["close"] < df["open"])
    return _as_sig(call, put, df.index)


def mom_donchian_breakout(df: pd.DataFrame) -> pd.Series:
    """Rompimento de Donchian 20 velas com corpo forte e tendencia H1 alinhada."""
    hi20 = df["high"].shift(1).rolling(20, min_periods=20).max()
    lo20 = df["low"].shift(1).rolling(20, min_periods=20).min()
    adx_ok = df["adx_14"] >= 22
    body_ok = (df["body_ratio"] >= 0.60) & (df["body_vs_atr"] <= 2.0)
    call = (df["close"] > hi20) & (df["h1_trend"] == 1) & adx_ok & body_ok
    put = (df["close"] < lo20) & (df["h1_trend"] == 0) & adx_ok & body_ok
    return _as_sig(call, put, df.index)


def mom_macd_hist_accel(df: pd.DataFrame) -> pd.Series:
    """Aceleracao do histograma MACD alinhada a M15/H1 e inclinacao EMA21."""
    mh = df["macd_hist"]
    accel_up = (mh > 0) & (mh > mh.shift(1)) & (mh.shift(1) <= 0)
    accel_dn = (mh < 0) & (mh < mh.shift(1)) & (mh.shift(1) >= 0)
    adx_ok = df["adx_14"] >= 20
    call = accel_up & (df["m15_trend"] == 1) & (df["h1_trend"] == 1) & (df["ema_21_slope"] > 0) & adx_ok
    put = accel_dn & (df["m15_trend"] == 0) & (df["h1_trend"] == 0) & (df["ema_21_slope"] < 0) & adx_ok
    return _as_sig(call, put, df.index)


def mom_marubozu_continuation(df: pd.DataFrame) -> pd.Series:
    """Marubozu controlado (0.8-1.7 ATR) alinhado com EMA21 e M15 -> continuacao."""
    rng_atr = (df["high"] - df["low"]) / _valid_atr(df)
    controlled = (rng_atr >= 0.8) & (rng_atr <= 1.7)
    call = df["marubozu_bull"].astype(bool) & controlled & (df["close"] > df["ema_21"]) & (df["m15_trend"] == 1)
    put = df["marubozu_bear"].astype(bool) & controlled & (df["close"] < df["ema_21"]) & (df["m15_trend"] == 0)
    return _as_sig(call, put, df.index)


def mom_nr7_squeeze_break(df: pd.DataFrame) -> pd.Series:
    """Squeeze de Bollinger (percentil 20 em 72 barras) seguido de vela de rompimento."""
    bw = df["bb_width"]
    q20 = bw.shift(1).rolling(72, min_periods=36).quantile(0.20)
    was_squeezed = bw.shift(1) <= q20
    hi4 = df["high"].shift(1).rolling(4, min_periods=4).max()
    lo4 = df["low"].shift(1).rolling(4, min_periods=4).min()
    call = was_squeezed & (df["close"] > hi4) & (df["body_ratio"] >= 0.65)
    put = was_squeezed & (df["close"] < lo4) & (df["body_ratio"] >= 0.65)
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 4: ESTRATEGIAS PROBABILISTICAS CLASSICAS M5 (VIDEOS CAT 10)
# =============================================================================

def prob_mhi_minority(df: pd.DataFrame) -> pd.Series:
    """MHI M5 classico sem gale: fecha 3a vela do bloco de 15m -> aposta na cor minoritaria."""
    ts = _utc_ts(df)
    # Velas de 5m com abertura :10, :25, :40, :55 fecham o bloco de 15m (prevendo :15,:30,:45,:00)
    is_slot = ts.dt.minute.isin([10, 25, 40, 55])
    d0 = df["direction"]
    d1 = d0.shift(1)
    d2 = d0.shift(2)
    no_doji = (d0 != 0) & (d1 != 0) & (d2 != 0)
    s3 = d0 + d1 + d2
    # Maioria verde (s3 > 0) -> minoria PUT (-1); maioria vermelha (s3 < 0) -> minoria CALL (+1)
    call = is_slot & no_doji & (s3 < 0)
    put = is_slot & no_doji & (s3 > 0)
    return _as_sig(call, put, df.index)


def prob_torres_gemeas(df: pd.DataFrame) -> pd.Series:
    """Torres Gemeas M5 sem gale: na ultima vela do bloco de 20m, replica cor da 1a vela."""
    ts = _utc_ts(df)
    # Abertura :15, :35, :55 -> preve :20, :40, :00; 1a vela do quadrante foi 3 barras antes
    is_slot = ts.dt.minute.isin([15, 35, 55])
    first_dir = df["direction"].shift(3)
    call = is_slot & (first_dir > 0)
    put = is_slot & (first_dir < 0)
    return _as_sig(call, put, df.index)


def prob_alternation_chop(df: pd.DataFrame) -> pd.Series:
    """Regime lateral (ADX < 18, EMAs coladas) -> alternancia de cor (fade de 1 vela)."""
    atr = _valid_atr(df)
    chop = (df["adx_14"] < 18) & ((df["ema_9"] - df["ema_21"]).abs() <= 0.30 * atr)
    mid_band = (df["bb_pos"] >= 0.15) & (df["bb_pos"] <= 0.85)
    not_doji = df["body_ratio"] >= 0.35
    call = chop & mid_band & not_doji & (df["direction"] < 0)
    put = chop & mid_band & not_doji & (df["direction"] > 0)
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 5: SAZONALIDADE, RELOGIO INSTITUCIONAL & ABERTURA DE SESSAO
# =============================================================================

def time_hour_turn_reversion(df: pd.DataFrame) -> pd.Series:
    """Virada de hora cheia (:55 -> :00): fade de impulso >= 1.2 ATR nos ultimos 15 min."""
    ts = _utc_ts(df)
    is_turn = ts.dt.minute == 55
    atr = _valid_atr(df)
    move3 = (df["close"] - df["open"].shift(2)) / atr
    call = is_turn & (move3 <= -1.2)
    put = is_turn & (move3 >= 1.2)
    return _as_sig(call, put, df.index)


def time_london_ny_open_orb(df: pd.DataFrame) -> pd.Series:
    """Opening Range Breakout nas aberturas de Londres (08:00 UTC) e NY (13:30 UTC)."""
    ts = _utc_ts(df)
    hm = ts.dt.hour * 60 + ts.dt.minute
    in_open = hm.isin([8 * 60, 8 * 60 + 5, 13 * 60 + 30, 13 * 60 + 35])
    pre_hi = df["high"].shift(1).rolling(6, min_periods=6).max()
    pre_lo = df["low"].shift(1).rolling(6, min_periods=6).min()
    body_ok = df["body_ratio"] >= 0.50
    call = in_open & (df["close"] > pre_hi) & body_ok
    put = in_open & (df["close"] < pre_lo) & body_ok
    return _as_sig(call, put, df.index)


def time_london_fix_reversal(df: pd.DataFrame) -> pd.Series:
    """Reversao pos-fix de Londres (15:55-16:05 UTC = 12:55-13:05 BRT) apos corrida de 15m."""
    ts = _utc_ts(df)
    hm = ts.dt.hour * 60 + ts.dt.minute
    in_fix = hm.isin([15 * 60 + 55, 16 * 60, 16 * 60 + 5])
    atr = _valid_atr(df)
    move3 = (df["close"] - df["open"].shift(2)) / atr
    call = in_fix & (move3 <= -0.8)
    put = in_fix & (move3 >= 0.8)
    return _as_sig(call, put, df.index)


def time_funding_clock_fade(df: pd.DataFrame) -> pd.Series:
    """Virada do settlement de funding 8h (23:55, 07:55, 15:55 UTC): fade de corrida previa."""
    ts = _utc_ts(df)
    hm = ts.dt.hour * 60 + ts.dt.minute
    in_fund = hm.isin([23 * 60 + 55, 7 * 60 + 55, 15 * 60 + 55, 0, 8 * 60, 16 * 60])
    atr = _valid_atr(df)
    move3 = (df["close"] - df["open"].shift(2)) / atr
    call = in_fund & (move3 <= -0.9)
    put = in_fund & (move3 >= 0.9)
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 6: NUMEROS REDONDOS, GAPS & ESTRUTURA INTRADIARIA
# =============================================================================

def struct_round_number_reject(df: pd.DataFrame) -> pd.Series:
    """Rejeicao com pavio >= 35% em numero redondo psicologico (escala causal do preco)."""
    c = df["close"].clip(lower=1e-9)
    mag = np.power(10.0, np.floor(np.log10(c)))
    step = 0.005 * mag  # 50 pips em EURUSD (0.005), 0.50 em USDJPY, 50 em BTC ~50k
    nearest_hi = np.ceil(df["open"] / step) * step
    nearest_lo = np.floor(df["open"] / step) * step
    rej_hi = (df["high"] >= nearest_hi) & (df["close"] < nearest_hi) & (df["upper_wick_ratio"] >= 0.38)
    rej_lo = (df["low"] <= nearest_lo) & (df["close"] > nearest_lo) & (df["lower_wick_ratio"] >= 0.38)
    alive = _not_dead_vol(df)
    return _as_sig(rej_lo & alive, rej_hi & alive, df.index)


def struct_gap_fill(df: pd.DataFrame) -> pd.Series:
    """Gap de abertura >= 0.25 ATR ainda aberto no fechamento da vela -> preenchimento."""
    atr = _valid_atr(df)
    prev_c = df["close"].shift(1)
    gap = df["open"] - prev_c
    # So em barras contiguas ou pequenas pausas (evitar gap de fim de semana sem liquidez)
    ts = _utc_ts(df)
    dt_min = ts.diff().dt.total_seconds() / 60.0
    gap_up_open = (gap >= 0.25 * atr) & (df["close"] > prev_c) & (dt_min <= 60)
    gap_dn_open = (gap <= -0.25 * atr) & (df["close"] < prev_c) & (dt_min <= 60)
    return _as_sig(gap_dn_open, gap_up_open, df.index)


def struct_prev_day_hl_fade(df: pd.DataFrame) -> pd.Series:
    """Rejeicao na maxima ou minima do dia UTC anterior (100% causal)."""
    ts = _utc_ts(df)
    day = ts.dt.floor("D")
    daily = pd.DataFrame({"day": day, "high": df["high"], "low": df["low"]}).groupby("day").agg(
        prev_day_hi=("high", "max"), prev_day_lo=("low", "min")
    ).shift(1)
    p_hi = day.map(daily["prev_day_hi"])
    p_lo = day.map(daily["prev_day_lo"])
    rej_hi = (df["high"] >= p_hi) & (df["close"] < p_hi) & (df["upper_wick_ratio"] >= 0.35)
    rej_lo = (df["low"] <= p_lo) & (df["close"] > p_lo) & (df["lower_wick_ratio"] >= 0.35)
    return _as_sig(rej_lo, rej_hi, df.index)


def struct_vwap_session_revert(df: pd.DataFrame) -> pd.Series:
    """Reversao ao VWAP/TWAP intradiario UTC quando preco desvia >= 2.0 desvios + RSI7 extremo."""
    ts = _utc_ts(df)
    day = ts.dt.floor("D")
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0).clip(lower=0)
    w = vol.where(vol > 0, 1.0)
    cum_w = w.groupby(day).cumsum()
    cum_wp = (w * tp).groupby(day).cumsum()
    vwap = cum_wp / cum_w.replace(0, np.nan)
    # Desvio padrao causal intradiario (usando barras ja fechadas do dia, minimo 12 velas)
    diff = df["close"] - vwap
    bar_in_day = df.groupby(day).cumcount() + 1
    cum_sq = (diff ** 2).groupby(day).cumsum()
    sd = np.sqrt((cum_sq / bar_in_day).clip(lower=0)).replace(0, np.nan)
    z = diff / sd
    ready = bar_in_day >= 12
    call = ready & (z <= -2.0) & (df["rsi_7"] <= 25)
    put = ready & (z >= 2.0) & (df["rsi_7"] >= 75)
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 7: VOLATILIDADE & MICROESTRUTURA DE RANGE
# =============================================================================

def vol_expansion_fade_high_atr(df: pd.DataFrame) -> pd.Series:
    """Em regime de alta volatilidade (ATR% > percentil 85/288), fade de corpo >= 1.2 ATR."""
    atr_pct = df["atr_pct"]
    q85 = atr_pct.shift(1).rolling(288, min_periods=100).quantile(0.85)
    high_vol = atr_pct > q85
    big_body = df["body_vs_atr"] >= 1.2
    call = high_vol & big_body & (df["close"] < df["open"])
    put = high_vol & big_body & (df["close"] > df["open"])
    return _as_sig(call, put, df.index)


def vol_inside_bar_break_follow(df: pd.DataFrame) -> pd.Series:
    """Inside bar em t-1 seguida de rompimento da vela-mae em t -> continuacao."""
    was_ib = df["inside_bar"].shift(1).fillna(False).astype(bool)
    mother_hi = df["high"].shift(2)
    mother_lo = df["low"].shift(2)
    body_ok = df["body_ratio"] >= 0.50
    call = was_ib & (df["close"] > mother_hi) & body_ok
    put = was_ib & (df["close"] < mother_lo) & body_ok
    return _as_sig(call, put, df.index)


def vol_wick_fill_continuation(df: pd.DataFrame) -> pd.Series:
    """Teoria contraria ao pin bar: pavio longo em tendencia forte tende a ser preenchido."""
    adx_ok = df["adx_14"] >= 25
    up_mtf = (df["m15_trend"] == 1) & (df["h1_trend"] == 1)
    dn_mtf = (df["m15_trend"] == 0) & (df["h1_trend"] == 0)
    # Pavio superior longo em tendencia de alta forte -> preco volta para preencher pavio (CALL)
    call = up_mtf & adx_ok & (df["upper_wick_ratio"] >= 0.45) & (df["close"] >= df["open"])
    put = dn_mtf & adx_ok & (df["lower_wick_ratio"] >= 0.45) & (df["close"] <= df["open"])
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 8: ORDER FLOW TAKER, PERP-SPOT BASIS & FUNDING (CRIPTO)
# =============================================================================

def of_taker_absorption_fade(df: pd.DataFrame) -> pd.Series:
    """Divergencia de absorcao: vela verde com taker_buy_ratio < 0.45 -> PUT (e inverso)."""
    if "taker_buy_base" not in df.columns:
        return _zero(df)
    vol = df["volume"].replace(0, np.nan)
    tbr = (df["taker_buy_base"] / vol).clip(0.0, 1.0)
    rng_atr = (df["high"] - df["low"]) / _valid_atr(df)
    put = (df["close"] > df["open"]) & (tbr < 0.45) & (rng_atr >= 0.9)
    call = (df["close"] < df["open"]) & (tbr > 0.55) & (rng_atr >= 0.9)
    return _as_sig(call, put, df.index)


def of_taker_climax_fade(df: pd.DataFrame) -> pd.Series:
    """Exaustao de fluxo agressor: taker_buy_ratio >= 0.70 (ou <= 0.30) + volume >= 1.6x media."""
    if "taker_buy_base" not in df.columns:
        return _zero(df)
    vol = df["volume"].replace(0, np.nan)
    tbr = (df["taker_buy_base"] / vol).clip(0.0, 1.0)
    vol_ma = vol.shift(1).rolling(24, min_periods=12).mean().replace(0, np.nan)
    vol_spike = (vol / vol_ma) >= 1.6
    put = vol_spike & (tbr >= 0.70) & (df["close"] > df["open"])
    call = vol_spike & (tbr <= 0.30) & (df["close"] < df["open"])
    return _as_sig(call, put, df.index)


def of_cvd_divergence_reversal(df: pd.DataFrame) -> pd.Series:
    """Divergencia Preco vs CVD 6 velas: nova maxima com CVD6 < 0 -> PUT (e inverso)."""
    if "taker_buy_base" not in df.columns:
        return _zero(df)
    vol = df["volume"].replace(0, np.nan)
    tbr = (df["taker_buy_base"] / vol).clip(0.0, 1.0)
    delta = 2.0 * tbr - 1.0
    cvd6 = delta.rolling(6, min_periods=6).sum()
    new_hi = df["close"] >= df["close"].shift(1).rolling(6, min_periods=6).max()
    new_lo = df["close"] <= df["close"].shift(1).rolling(6, min_periods=6).min()
    put = new_hi & (cvd6 < -0.35) & (df["rsi_7"] >= 65)
    call = new_lo & (cvd6 > 0.35) & (df["rsi_7"] <= 35)
    return _as_sig(call, put, df.index)


def deriv_perp_basis_revert(df: pd.DataFrame) -> pd.Series:
    """Basis Perp-Spot z-score 24 velas alem de +/- 2.0 com spot esticado -> reversao."""
    if "perp_spot_basis_bps" not in df.columns:
        return _zero(df)
    b = df["perp_spot_basis_bps"]
    mu = b.shift(1).rolling(24, min_periods=16).mean()
    sd = b.shift(1).rolling(24, min_periods=16).std().replace(0, np.nan)
    z = (b - mu) / sd
    put = (z >= 2.0) & (df["close"] > df["open"])
    call = (z <= -2.0) & (df["close"] < df["open"])
    return _as_sig(call, put, df.index)


def deriv_funding_crowd_fade(df: pd.DataFrame) -> pd.Series:
    """Funding rate extremo (>= +3 bps ou <= -3 bps) com RSI7 esticado -> fade da multidao."""
    if "funding_rate_bps" not in df.columns:
        return _zero(df)
    fr = df["funding_rate_bps"]
    put = (fr >= 3.0) & (df["rsi_7"] >= 75) & (df["close"] > df["open"])
    call = (fr <= -3.0) & (df["rsi_7"] <= 25) & (df["close"] < df["open"])
    return _as_sig(call, put, df.index)


# =============================================================================
# FAMILIA 9: CORRELACAO & LEAD-LAG ENTRE ATIVOS (CROSS-ASSET CAUSAL)
# =============================================================================

def xasset_btc_lead_alts(df: pd.DataFrame) -> pd.Series:
    """Lead-Lag BTC -> Alts: BTC dispara (>= 1.2 ATR), alt atrasada -> catch-up."""
    if "btc_ret_1_atr" not in df.columns:
        return _zero(df)
    ret_atr = (df["close"] - df["open"]) / _valid_atr(df)
    btc_r = df["btc_ret_1_atr"]
    # Ignora se a propria serie for BTC (diff == 0)
    is_alt = (ret_atr - btc_r).abs().rolling(12, min_periods=3).mean() > 0.05
    call = is_alt & (btc_r >= 1.2) & (ret_atr < 0.45 * btc_r) & ((btc_r - ret_atr) >= 0.7)
    put = is_alt & (btc_r <= -1.2) & (ret_atr > 0.45 * btc_r) & ((ret_atr - btc_r) >= 0.7)
    return _as_sig(call, put, df.index)


def xasset_btc_alt_spread_mr(df: pd.DataFrame) -> pd.Series:
    """Spread Alt - BTC: alt estica >= 1.5 ATR alem do BTC em 1 vela -> reversao relativa."""
    if "btc_ret_1_atr" not in df.columns:
        return _zero(df)
    ret_atr = (df["close"] - df["open"]) / _valid_atr(df)
    btc_r = df["btc_ret_1_atr"]
    spread = ret_atr - btc_r
    is_alt = spread.abs().rolling(12, min_periods=3).mean() > 0.05
    put = is_alt & (spread >= 1.5) & (df["close"] > df["open"])
    call = is_alt & (spread <= -1.5) & (df["close"] < df["open"])
    return _as_sig(call, put, df.index)


def xasset_dxy_lead_forex(df: pd.DataFrame) -> pd.Series:
    """Lead-Lag DXY (ou cesta USD) -> Forex: impulso USD nao precificado -> catch-up."""
    if "usd_driver_z" not in df.columns or "usd_sign" not in df.columns:
        return _zero(df)
    # usd_sign = +1 para pares USDXXX (USD sobe -> par sobe), -1 para XXXUSD (USD sobe -> par cai)
    drv_z = df["usd_driver_z"]
    usign = df["usd_sign"]
    ret_atr = (df["close"] - df["open"]) / _valid_atr(df)
    expected_dir = np.sign(drv_z) * usign
    # Impulso forte do dolar (|z| >= 1.6), mas o par ainda nao andou na direcao esperada
    strong_usd = (drv_z.abs() >= 1.6) & (usign != 0)
    lagging = (ret_atr * expected_dir) < 0.35
    call = strong_usd & lagging & (expected_dir > 0)
    put = strong_usd & lagging & (expected_dir < 0)
    return _as_sig(call, put, df.index)


# =============================================================================
# REGISTRO OFICIAL DE TEORIAS (>= 25; aqui: 40 teorias)
# =============================================================================

THEORIES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    # Familia 1: Price Action & Videos / SMC
    "pa_climax_fade": pa_climax_fade,
    "pa_small_to_climax_fade": pa_small_to_climax_fade,
    "pa_pin_bar_sr_reversal": pa_pin_bar_sr_reversal,
    "pa_engulfing_mtf_trend": pa_engulfing_mtf_trend,
    "pa_engulfing_bb_reversal": pa_engulfing_bb_reversal,
    "pa_morning_evening_star_ext": pa_morning_evening_star_ext,
    "pa_liquidity_sweep_fakeout": pa_liquidity_sweep_fakeout,
    # Familia 2: Reversao a Media & Osciladores
    "mr_bb_rsi_extreme": mr_bb_rsi_extreme,
    "mr_bb25_snapback": mr_bb25_snapback,
    "mr_zscore_return_fade": mr_zscore_return_fade,
    "mr_ema21_overextension": mr_ema21_overextension,
    "mr_cci_stoch_double_extreme": mr_cci_stoch_double_extreme,
    "mr_streak_exhaustion_4": mr_streak_exhaustion_4,
    # Familia 3: Momentum, Tendencia & Pullbacks
    "mom_mtf_ema_pullback": mom_mtf_ema_pullback,
    "mom_donchian_breakout": mom_donchian_breakout,
    "mom_macd_hist_accel": mom_macd_hist_accel,
    "mom_marubozu_continuation": mom_marubozu_continuation,
    "mom_nr7_squeeze_break": mom_nr7_squeeze_break,
    # Familia 4: Probabilisticas Classicas M5
    "prob_mhi_minority": prob_mhi_minority,
    "prob_torres_gemeas": prob_torres_gemeas,
    "prob_alternation_chop": prob_alternation_chop,
    # Familia 5: Sazonalidade & Relogio Institucional
    "time_hour_turn_reversion": time_hour_turn_reversion,
    "time_london_ny_open_orb": time_london_ny_open_orb,
    "time_london_fix_reversal": time_london_fix_reversal,
    "time_funding_clock_fade": time_funding_clock_fade,
    # Familia 6: Numeros Redondos, Gaps & Estrutura Intradiaria
    "struct_round_number_reject": struct_round_number_reject,
    "struct_gap_fill": struct_gap_fill,
    "struct_prev_day_hl_fade": struct_prev_day_hl_fade,
    "struct_vwap_session_revert": struct_vwap_session_revert,
    # Familia 7: Volatilidade & Microestrutura de Range
    "vol_expansion_fade_high_atr": vol_expansion_fade_high_atr,
    "vol_inside_bar_break_follow": vol_inside_bar_break_follow,
    "vol_wick_fill_continuation": vol_wick_fill_continuation,
    # Familia 8: Order Flow Taker, Basis & Funding
    "of_taker_absorption_fade": of_taker_absorption_fade,
    "of_taker_climax_fade": of_taker_climax_fade,
    "of_cvd_divergence_reversal": of_cvd_divergence_reversal,
    "deriv_perp_basis_revert": deriv_perp_basis_revert,
    "deriv_funding_crowd_fade": deriv_funding_crowd_fade,
    # Familia 9: Correlacao & Lead-Lag entre Ativos
    "xasset_btc_lead_alts": xasset_btc_lead_alts,
    "xasset_btc_alt_spread_mr": xasset_btc_alt_spread_mr,
    "xasset_dxy_lead_forex": xasset_dxy_lead_forex,
}

THEORY_FAMILY: dict[str, str] = {
    name: (
        "price_action" if name.startswith("pa_") else
        "mean_reversion" if name.startswith("mr_") else
        "momentum" if name.startswith("mom_") else
        "probabilistic" if name.startswith("prob_") else
        "seasonality_clock" if name.startswith("time_") else
        "structure_levels" if name.startswith("struct_") else
        "volatility" if name.startswith("vol_") else
        "orderflow_derivs" if name.startswith(("of_", "deriv_")) else
        "cross_asset"
    )
    for name in THEORIES
}


def signals(df_features: pd.DataFrame) -> pd.DataFrame:
    """Executa todas as teorias causais e devolve DataFrame (uma coluna por teoria)."""
    cols = {}
    for name, fn in THEORIES.items():
        s = fn(df_features)
        cols[name] = s.astype(np.int8).to_numpy()
    return pd.DataFrame(cols, index=df_features.index)
