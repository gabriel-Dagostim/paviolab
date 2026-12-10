"""Infraestrutura comum do experimento sim10 (janelas de 10+ velas, zero look-ahead).

Fornece:
  - Controle de prioridade de processo abaixo do normal (protege executor ao vivo).
  - Estatisticas rigorosas: Wilson 95%, teste binomial unilateral vs breakeven 86% (53,76%),
    correcao Benjamini-Hochberg (BH FDR), EV 86%/88%, max losing streak.
  - Motor causal de features de janela de 10+ velas (lags 0..9 de anatomia, tipologia de
    11 estados para Markov, estatisticas agregadas da janela de 10 e 20 velas, regime de
    volatilidade causal, sessao BRT, order flow cripto e macro 5m causal).
  - Avaliador de latencia real em +0s/+3s/+6s/+10s usando velas de 1 segundo (jun-out/2026).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import math
import sys
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = LAB_ROOT
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

HIST_DIR = ROOT / "data" / "history_max"
S1_DIR = HIST_DIR / "s1"
M1_DIR = HIST_DIR / "m1"
MACRO5M_DIR = ROOT / "data" / "alpha_free" / "macro_5m"
MACRO_DAILY_PATH = ROOT / "data" / "macro" / "daily_drivers.parquet"
REPORTS_DIR = ROOT / "reports"
CACHE_DIR = REPORTS_DIR / "sim10_cache"

BRT = timezone(timedelta(hours=-3))
PAYOUT_86 = 0.86
BE_86 = 1.0 / (1.0 + PAYOUT_86)  # 0.5376344...
PAYOUT_88 = 0.88
BE_88 = 1.0 / (1.0 + PAYOUT_88)  # 0.5319149...

CRYPTO_SYMS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT",
    "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT",
]
CORE_CRYPTO_S1 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]

FOREX_SYMS = [
    "AUDCAD", "AUDJPY", "AUDNZD", "AUDUSD", "CADJPY",
    "CHFJPY", "EURAUD", "EURCAD", "EURCHF", "EURGBP",
    "EURJPY", "EURUSD", "GBPAUD", "GBPCAD", "GBPJPY",
    "GBPUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY",
]

FOREX_LIQUID_SESSIONS = ("londres", "overlap", "ny")
ALL_SESSIONS = ("asia", "londres", "overlap", "ny", "noite")
VOL_REGIMES = ("baixa", "normal", "alta", "extrema")

# Tipologia causal de 11 estados para Cadeia de Markov
CANDLE_TYPE_NAMES = [
    "DOJI",           # 0
    "CLIMAX_BULL",    # 1
    "CLIMAX_BEAR",    # 2
    "MARUBOZU_BULL",  # 3
    "MARUBOZU_BEAR",  # 4
    "PIN_BULL",       # 5
    "PIN_BEAR",       # 6
    "STRONG_BULL",    # 7
    "STRONG_BEAR",    # 8
    "NORMAL_BULL",    # 9
    "NORMAL_BEAR",    # 10
]
N_CANDLE_TYPES = len(CANDLE_TYPE_NAMES)


def set_below_normal_priority() -> None:
    """Reduz a prioridade do processo atual para BELOW_NORMAL no Windows (64-bit seguro)."""
    if sys.platform == "win32":
        try:
            import ctypes
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.SetPriorityClass.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            k32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confianca de Wilson 95% para proporcao binomial."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def binom_p_gt(wins: int, n: int, p0: float = BE_86) -> float:
    """p-valor unilateral H1: WR > p0 (teste binomial exato)."""
    if n <= 0:
        return 1.0
    return float(binom.sf(int(wins) - 1, int(n), p0))


def benjamini_hochberg(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Correcao de multiplas hipoteses Benjamini-Hochberg (FDR)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=float)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def max_losing_streak(wins: np.ndarray) -> int:
    """Maior sequencia consecutiva de derrotas."""
    if len(wins) == 0:
        return 0
    arr = np.asarray(wins, dtype=np.int8)
    best = 0
    cur = 0
    for v in arr:
        if v == 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def summarize_trades(wins: np.ndarray, ties: np.ndarray | None = None, p0: float = BE_86) -> dict[str, Any]:
    """Resumo estatistico padronizado sob regra Digital (empate = derrota)."""
    w_arr = np.asarray(wins, dtype=np.int8)
    n = int(len(w_arr))
    w = int(w_arr.sum()) if n else 0
    t = int(np.asarray(ties, dtype=np.int8).sum()) if (ties is not None and n) else 0
    wr_d = w / n if n > 0 else 0.0
    wr_b = w / (n - t) if (n - t) > 0 else 0.0
    lo, hi = wilson_ci(w, n)
    ev86 = wr_d * PAYOUT_86 - (1.0 - wr_d) if n > 0 else 0.0
    ev88 = wr_d * PAYOUT_88 - (1.0 - wr_d) if n > 0 else 0.0
    pval = binom_p_gt(w, n, p0) if n > 0 else 1.0
    return {
        "trades": n,
        "wins": w,
        "ties": t,
        "tie_rate": round(t / n, 4) if n else 0.0,
        "wr_digital": round(wr_d, 4),
        "wr_binary": round(wr_b, 4),
        "wilson_lo": round(lo, 4),
        "wilson_hi": round(hi, 4),
        "ev_86": round(ev86, 4),
        "ev_88": round(ev88, 4),
        "p_vs_be86": float(f"{pval:.3e}") if pval < 1e-4 else round(pval, 6),
        "max_loss_streak": max_losing_streak(w_arr) if n else 0,
    }


def session_brt_from_hour(hour_brt: np.ndarray) -> np.ndarray:
    """Classifica sessao BRT compativel com o restante do laboratorio."""
    h = np.asarray(hour_brt, dtype=np.int16)
    return np.select(
        [h < 5, h < 9, h < 13, h < 18],
        ["asia", "londres", "overlap", "ny"],
        default="noite",
    )


def _color_streak(direction: np.ndarray) -> np.ndarray:
    """Sequencia consecutiva causal de velas da mesma cor (+k verde, -k vermelha, 0 doji)."""
    d = np.sign(np.nan_to_num(direction, nan=0.0)).astype(np.int8)
    out = np.zeros(len(d), dtype=np.int16)
    cur = 0
    for i in range(len(d)):
        di = int(d[i])
        if di > 0:
            cur = cur + 1 if cur > 0 else 1
        elif di < 0:
            cur = cur - 1 if cur < 0 else -1
        else:
            cur = 0
        out[i] = cur
    return out


def classify_candle_types(df: pd.DataFrame) -> np.ndarray:
    """Classifica cada vela fechada em 11 tipos causais mutuamente exclusivos."""
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    rng = h - l
    body_r = df["body_ratio"].to_numpy(dtype=np.float64)
    up_r = df["upper_wick_ratio"].to_numpy(dtype=np.float64)
    lo_r = df["lower_wick_ratio"].to_numpy(dtype=np.float64)
    atr_prev = df["atr_14"].shift(1).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rng_prior_atr = np.where(atr_prev > 0, rng / atr_prev, np.nan)

    green = c > o
    red = c < o
    doji = (body_r <= 0.10) | (rng <= 0.0) | (c == o)
    climax_bull = (~doji) & green & (rng_prior_atr >= 1.8) & (body_r >= 0.50)
    climax_bear = (~doji) & red & (rng_prior_atr >= 1.8) & (body_r >= 0.50)
    maru_bull = (~doji) & (~climax_bull) & green & (body_r >= 0.80)
    maru_bear = (~doji) & (~climax_bear) & red & (body_r >= 0.80)
    pin_bull = (~doji) & (~climax_bull) & (~climax_bear) & (~maru_bull) & (~maru_bear) & (lo_r >= 0.55) & (up_r <= 0.20) & (body_r <= 0.35)
    pin_bear = (~doji) & (~climax_bull) & (~climax_bear) & (~maru_bull) & (~maru_bear) & (~pin_bull) & (up_r >= 0.55) & (lo_r <= 0.20) & (body_r <= 0.35)
    assigned = doji | climax_bull | climax_bear | maru_bull | maru_bear | pin_bull | pin_bear
    strong_bull = (~assigned) & green & (body_r >= 0.50)
    strong_bear = (~assigned) & red & (body_r >= 0.50)
    assigned = assigned | strong_bull | strong_bear
    normal_bull = (~assigned) & green

    out = np.full(len(df), 10, dtype=np.int8)  # default NORMAL_BEAR
    out[normal_bull] = 9
    out[strong_bear] = 8
    out[strong_bull] = 7
    out[pin_bear] = 6
    out[pin_bull] = 5
    out[maru_bear] = 4
    out[maru_bull] = 3
    out[climax_bear] = 2
    out[climax_bull] = 1
    out[doji] = 0
    return out


def add_sim10_window_features(feat: pd.DataFrame, include_lags: bool = True) -> pd.DataFrame:
    """Adiciona features estritamente causais da janela de 10+ velas (t-9..t) sobre build_features.

    Nenhuma coluna usa informacao > t. Pode ser chamada diretamente sobre `build_features(raw)`
    (inclusive dentro de `theories_sim10.py`).
    """
    df = feat.copy()
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    l = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)
    rng = (h - l)
    safe_rng = rng.replace(0.0, np.nan)
    atr = df["atr_14"].astype(np.float64)
    safe_atr = atr.replace(0.0, np.nan)
    prior_atr = atr.shift(1).replace(0.0, np.nan)

    new_cols: dict[str, Any] = {}

    # Anatomia normalizada da vela t
    ret_1 = (c - o) / o.replace(0.0, np.nan)
    ret_1_atr = ((c - o) / safe_atr).clip(-6.0, 6.0)
    range_vs_atr = (rng / safe_atr).clip(0.0, 8.0)
    rng_vs_prior_atr = (rng / prior_atr).clip(0.0, 10.0)
    wick_imb = df["lower_wick_ratio"].astype(np.float64) - df["upper_wick_ratio"].astype(np.float64)
    close_pos = ((c - l) / safe_rng).fillna(0.5)
    body_ratio = df["body_ratio"].astype(np.float64)
    direction = df["direction"].astype(np.float64)

    new_cols["ret_1"] = ret_1
    new_cols["ret_1_atr"] = ret_1_atr
    new_cols["range_vs_atr"] = range_vs_atr
    new_cols["rng_vs_prior_atr"] = rng_vs_prior_atr
    new_cols["wick_imbalance"] = wick_imb
    new_cols["close_pos_in_range"] = close_pos

    streak = _color_streak(direction.to_numpy())
    new_cols["color_streak"] = streak.astype(np.float32)
    new_cols["abs_color_streak"] = np.abs(streak).astype(np.float32)

    ctype = classify_candle_types(df)
    new_cols["candle_type"] = ctype

    # Volatilidade e relogio causal
    atr_pct = df["atr_pct"].astype(np.float64)
    atr_ma24 = atr.rolling(24, min_periods=12).mean().replace(0.0, np.nan)
    new_cols["atr_rel_24"] = atr / atr_ma24
    tr_fast = rng.rolling(5, min_periods=3).mean()
    tr_slow = rng.rolling(50, min_periods=20).mean().replace(0.0, np.nan)
    new_cols["vol_ratio_5_50"] = tr_fast / tr_slow

    hl = np.log((h / l.replace(0.0, np.nan)).clip(lower=1e-9))
    co = np.log((c / o.replace(0.0, np.nan)).clip(lower=1e-9))
    gk = np.sqrt(np.maximum(0.0, 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)))
    new_cols["gk_vol_z24"] = (gk - gk.rolling(24, min_periods=12).mean()) / gk.rolling(24, min_periods=12).std().replace(0.0, np.nan)
    new_cols["macd_hist_atr"] = df["macd_hist"].astype(np.float64) / safe_atr

    # Regime de volatilidade causal (quantis das 288 velas ANTERIORES -> shift(1))
    atr_prev_s = atr_pct.shift(1)
    q25 = atr_prev_s.rolling(288, min_periods=72).quantile(0.25)
    q75 = atr_prev_s.rolling(288, min_periods=72).quantile(0.75)
    q90 = atr_prev_s.rolling(288, min_periods=72).quantile(0.90)
    vol_reg_id = np.select(
        [atr_pct <= q25, atr_pct <= q75, atr_pct <= q90],
        [0, 1, 2],
        default=3,
    ).astype(np.int8)
    vol_reg_id = np.where(q25.isna(), 1, vol_reg_id).astype(np.int8)
    new_cols["vol_regime_id"] = vol_reg_id

    # Hora / dia ciclicos
    ts = pd.to_datetime(df["timestamp"], utc=True) if "timestamp" in df.columns else pd.Series(pd.to_datetime(df.index, utc=True), index=df.index)
    utc_h = ts.dt.hour
    new_cols["hour_sin"] = np.sin(2.0 * np.pi * utc_h / 24.0)
    new_cols["hour_cos"] = np.cos(2.0 * np.pi * utc_h / 24.0)
    new_cols["dow_sin"] = np.sin(2.0 * np.pi * ts.dt.day_of_week / 7.0)
    new_cols["dow_cos"] = np.cos(2.0 * np.pi * ts.dt.day_of_week / 7.0)
    new_cols["sess_brt"] = session_brt_from_hour(df["hour_brt"].to_numpy())

    # Estatisticas da janela de 10 velas (t-9 .. t) - 100% causais
    w10_ret_atr = ((c - o.shift(9)) / safe_atr).clip(-15.0, 15.0)
    w10_sum_rng = rng.rolling(10, min_periods=10).sum().replace(0.0, np.nan)
    w10_hi = h.rolling(10, min_periods=10).max()
    w10_lo = l.rolling(10, min_periods=10).min()
    w10_prev9_hi = h.shift(1).rolling(9, min_periods=9).max()
    w10_prev9_lo = l.shift(1).rolling(9, min_periods=9).min()
    w10_prev9_max_rng = rng.shift(1).rolling(9, min_periods=9).max().replace(0.0, np.nan)
    w10_avg_rng_prev = rng.shift(1).rolling(10, min_periods=5).mean().replace(0.0, np.nan)

    new_cols["w10_ret_atr"] = w10_ret_atr
    new_cols["w10_efficiency"] = ((c - o.shift(9)).abs() / w10_sum_rng).clip(0.0, 1.0)
    new_cols["w10_dir_balance"] = direction.rolling(10, min_periods=10).sum()
    new_cols["w10_pos_in_range"] = ((c - w10_lo) / (w10_hi - w10_lo).replace(0.0, np.nan)).fillna(0.5)
    new_cols["w10_vol_accel"] = (range_vs_atr.rolling(3, min_periods=3).mean() / range_vs_atr.shift(3).rolling(7, min_periods=7).mean().replace(0.0, np.nan)).clip(0.0, 8.0)
    new_cols["w10_range_vs_max9"] = (rng / w10_prev9_max_rng).clip(0.0, 8.0)
    new_cols["w10_rng_mult10"] = (rng / w10_avg_rng_prev).clip(0.0, 10.0)
    new_cols["w10_last3_ret_atr"] = ((c - c.shift(3)) / safe_atr).clip(-10.0, 10.0)
    new_cols["w10_prev7_ret_atr"] = ((c.shift(3) - o.shift(9)) / safe_atr).clip(-12.0, 12.0)

    # Inclinacao linear (regressao OLS exata nos 10 fechamentos) e curvatura (aceleracao)
    # slope = sum_{k=0..9} (4.5 - k) * c_{t-k} / 82.5 / atr
    slope_num = sum((4.5 - k) * c.shift(k) for k in range(10))
    new_cols["w10_slope_atr"] = ((slope_num / 82.5) / safe_atr).clip(-3.0, 3.0)
    new_cols["w10_curvature_atr"] = (((c - c.shift(4)) - (c.shift(4) - c.shift(9))) / safe_atr).clip(-10.0, 10.0)

    # Contagens de anatomia e tipologia na janela de 10 velas
    is_climax = ((ctype == 1) | (ctype == 2)).astype(np.float32)
    is_doji = (ctype == 0).astype(np.float32)
    is_pin = ((ctype == 5) | (ctype == 6)).astype(np.float32)
    new_cols["w10_climax_cnt"] = pd.Series(is_climax, index=df.index).rolling(10, min_periods=10).sum()
    new_cols["w10_doji_cnt"] = pd.Series(is_doji, index=df.index).rolling(10, min_periods=10).sum()
    new_cols["w10_pin_cnt"] = pd.Series(is_pin, index=df.index).rolling(10, min_periods=10).sum()
    new_cols["w10_wick_imb_mean"] = wick_imb.rolling(10, min_periods=10).mean()
    new_cols["w10_body_ratio_mean"] = body_ratio.rolling(10, min_periods=10).mean()
    new_cols["w10_max_streak"] = pd.Series(np.abs(streak), index=df.index, dtype=np.float32).rolling(10, min_periods=10).max()
    new_cols["w10_close_outside_9"] = (
        (c > w10_prev9_hi).astype(np.int8) - (c < w10_prev9_lo).astype(np.int8)
    ).astype(np.float32)
    new_cols["w10_sweep_9"] = (
        ((l < w10_prev9_lo) & (c > w10_prev9_lo)).astype(np.int8)
        - ((h > w10_prev9_hi) & (c < w10_prev9_hi)).astype(np.int8)
    ).astype(np.float32)

    # Janela de 20 velas (contexto de medio prazo para 10+ velas)
    w20_sum_rng = rng.rolling(20, min_periods=20).sum().replace(0.0, np.nan)
    w20_hi = h.rolling(20, min_periods=20).max()
    w20_lo = l.rolling(20, min_periods=20).min()
    new_cols["w20_ret_atr"] = ((c - o.shift(19)) / safe_atr).clip(-20.0, 20.0)
    new_cols["w20_efficiency"] = ((c - o.shift(19)).abs() / w20_sum_rng).clip(0.0, 1.0)
    new_cols["w20_pos_in_range"] = ((c - w20_lo) / (w20_hi - w20_lo).replace(0.0, np.nan)).fillna(0.5)
    new_cols["w20_dir_balance"] = direction.rolling(20, min_periods=20).sum()

    # Indicadores defasados dentro da janela de 10 velas
    new_cols["rsi7_delta1"] = df["rsi_7"] - df["rsi_7"].shift(1)
    new_cols["rsi7_delta3"] = df["rsi_7"] - df["rsi_7"].shift(3)
    new_cols["rsi7_delta9"] = df["rsi_7"] - df["rsi_7"].shift(9)
    new_cols["bb_pos_delta1"] = df["bb_pos"] - df["bb_pos"].shift(1)
    new_cols["bb_pos_delta3"] = df["bb_pos"] - df["bb_pos"].shift(3)
    new_cols["dist_ema21_delta3"] = df["dist_ema_21_atr"] - df["dist_ema_21_atr"].shift(3)
    new_cols["dist_ema21_delta9"] = df["dist_ema_21_atr"] - df["dist_ema_21_atr"].shift(9)

    # Order flow cripto (se colunas Binance estiverem presentes)
    has_taker = "taker_buy_base" in df.columns
    if has_taker:
        vol = df["volume"].astype(np.float64).replace(0.0, np.nan)
        tbr = (df["taker_buy_base"].astype(np.float64) / vol).clip(0.0, 1.0).fillna(0.5)
        td = 2.0 * tbr - 1.0
        new_cols["taker_buy_ratio"] = tbr
        new_cols["taker_delta"] = td
        new_cols["cvd_3"] = td.rolling(3, min_periods=3).sum()
        new_cols["cvd_6"] = td.rolling(6, min_periods=6).sum()
        new_cols["cvd_10"] = td.rolling(10, min_periods=10).sum()
        new_cols["of_price_divergence"] = ret_1_atr.fillna(0.0) * (-td)
        if "num_trades" in df.columns and "quote_volume" in df.columns:
            nt = df["num_trades"].astype(np.float64)
            qv = df["quote_volume"].astype(np.float64)
            avg_sz = qv / nt.replace(0.0, np.nan)
            new_cols["num_trades_z24"] = (nt - nt.rolling(24, min_periods=12).mean()) / nt.rolling(24, min_periods=12).std().replace(0.0, np.nan)
            new_cols["quote_vol_z24"] = (qv - qv.rolling(24, min_periods=12).mean()) / qv.rolling(24, min_periods=12).std().replace(0.0, np.nan)
            new_cols["avg_trade_size_z24"] = (avg_sz - avg_sz.rolling(24, min_periods=12).mean()) / avg_sz.rolling(24, min_periods=12).std().replace(0.0, np.nan)

    # Volume z-score 24 (funciona em cripto; em forex pode ser tick count/0)
    v = df["volume"].astype(np.float64)
    new_cols["vol_z24"] = (v - v.rolling(24, min_periods=12).mean()) / v.rolling(24, min_periods=12).std().replace(0.0, np.nan)

    # Lags explicitos 1..9 das 5 dimensoes de anatomia (+ taker_delta se cripto)
    if include_lags:
        for lag in range(1, 10):
            new_cols[f"ret_atr_lag{lag}"] = ret_1_atr.shift(lag)
            new_cols[f"range_atr_lag{lag}"] = range_vs_atr.shift(lag)
            new_cols[f"body_ratio_lag{lag}"] = body_ratio.shift(lag)
            new_cols[f"wick_imb_lag{lag}"] = wick_imb.shift(lag)
            new_cols[f"close_pos_lag{lag}"] = close_pos.shift(lag)
            if has_taker:
                new_cols[f"taker_delta_lag{lag}"] = new_cols["taker_delta"].shift(lag)

    # Contiguidade causal das ultimas 10 velas (9 intervalos de exatamente 5 min)
    dt_eq5 = ts.diff().eq(pd.Timedelta(minutes=5))
    new_cols["w10_contiguous"] = dt_eq5.rolling(9, min_periods=9).sum().eq(9).fillna(False)

    extra = pd.DataFrame(new_cols, index=df.index)
    # Remove eventuais colunas ja existentes para evitar duplicatas
    drop_dup = [col for col in extra.columns if col in df.columns]
    if drop_dup:
        df = df.drop(columns=drop_dup)
    return pd.concat([df, extra], axis=1)


def extract_10bar_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extrai tensor (N, 10, 5) ordenado de t-9 ate t (anatomia normalizada).

    Canais por vela:
      0: ret_1_atr
      1: range_vs_atr
      2: body_ratio
      3: wick_imbalance
      4: close_pos_in_range
    """
    n = len(df)
    mat = np.zeros((n, 10, 5), dtype=np.float32)
    base_names = ["ret_1_atr", "range_vs_atr", "body_ratio", "wick_imbalance", "close_pos_in_range"]
    lag_prefixes = ["ret_atr_lag", "range_atr_lag", "body_ratio_lag", "wick_imb_lag", "close_pos_lag"]
    for ch in range(5):
        mat[:, 9, ch] = np.nan_to_num(df[base_names[ch]].to_numpy(dtype=np.float32), nan=0.0)
        for lag in range(1, 10):
            col = f"{lag_prefixes[ch]}{lag}"
            if col in df.columns:
                mat[:, 9 - lag, ch] = np.nan_to_num(df[col].to_numpy(dtype=np.float32), nan=0.0)
            else:
                mat[:, 9 - lag, ch] = np.nan_to_num(df[base_names[ch]].shift(lag).to_numpy(dtype=np.float32), nan=0.0)
    return mat


def extract_seq_tensor(df: pd.DataFrame, window: int = 20, include_taker: bool = True) -> np.ndarray:
    """Extrai tensor causal (N, window, C) para a rede sequencial 1D-CNN."""
    base_cols = ["ret_1_atr", "range_vs_atr", "body_ratio", "wick_imbalance", "close_pos_in_range"]
    if include_taker and "taker_delta" in df.columns:
        base_cols.append("taker_delta")
    else:
        base_cols.append("vol_z24")
    arr = np.column_stack([
        np.clip(np.nan_to_num(df[c].to_numpy(dtype=np.float32), nan=0.0), -6.0, 6.0)
        for c in base_cols
    ])  # (N, C)
    n, ch = arr.shape
    out = np.zeros((n, window, ch), dtype=np.float32)
    # Preenchimento vetorizado sem look-ahead: out[i, k] = arr[i - (window - 1 - k)]
    for k in range(window):
        lag = window - 1 - k
        if lag == 0:
            out[:, k, :] = arr
        else:
            out[lag:, k, :] = arr[:-lag, :]
    return out


def merge_macro_5m_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Mescla indices macro 5m (DXY, VIX, WTI, GOLD, SP500, US10Y) de forma 100% causal.

    Usa merge_asof backward com tolerancia de 15 min: uma vela macro so fica visivel
    quando ja fechou (mesmo timestamp de abertura da barra 5m ou anterior).
    """
    out = df.copy()
    ts_col = "ts_utc" if "ts_utc" in out.columns else "timestamp"
    out["_merge_ts"] = pd.to_datetime(out[ts_col], utc=True)
    orig_order = np.arange(len(out))
    out["_orig_idx"] = orig_order
    out = out.sort_values("_merge_ts")

    for name in ("DXY", "VIX", "WTI", "GOLD", "SP500", "US10Y"):
        p = MACRO5M_DIR / f"{name}_5m.parquet"
        if not p.exists():
            continue
        mdf = pd.read_parquet(p)
        if len(mdf) < 30:
            continue
        mdf["_merge_ts"] = pd.to_datetime(mdf["timestamp"], utc=True)
        mdf = mdf.drop_duplicates("_merge_ts").sort_values("_merge_ts")
        mc = mdf["close"].astype(np.float64)
        mu24 = mc.rolling(24, min_periods=12).mean()
        sd24 = mc.rolling(24, min_periods=12).std().replace(0.0, np.nan)
        feat_m = pd.DataFrame({
            "_merge_ts": mdf["_merge_ts"],
            f"m5_{name.lower()}_ret1": mc.pct_change(1).astype(np.float32),
            f"m5_{name.lower()}_ret3": mc.pct_change(3).astype(np.float32),
            f"m5_{name.lower()}_ret10": mc.pct_change(10).astype(np.float32),
            f"m5_{name.lower()}_z24": ((mc - mu24) / sd24).astype(np.float32),
        })
        out = pd.merge_asof(
            out,
            feat_m,
            on="_merge_ts",
            direction="backward",
            tolerance=pd.Timedelta(minutes=15),
        )

    out = out.sort_values("_orig_idx").drop(columns=["_merge_ts", "_orig_idx"]).reset_index(drop=True)
    return out


def eval_latency_1s(
    sym: str,
    timestamps: pd.Series | np.ndarray,
    directions: np.ndarray,
    nxt_open: np.ndarray,
    nxt_close: np.ndarray,
    lags: tuple[int, ...] = (0, 3, 6, 10),
    s1_series: pd.Series | None = None,
) -> dict[str, dict[str, Any]]:
    """Recalcula WR Digital em +0s, +3s, +6s, +10s para cripto em jun-out/2026 com velas 1s."""
    if s1_series is None:
        p = S1_DIR / f"{sym}_1s.parquet"
        if not p.exists():
            return {}
        s1_df = pd.read_parquet(p)
        s1_df["timestamp"] = pd.to_datetime(s1_df["timestamp"], utc=True)
        s1_series = s1_df.set_index("timestamp")["close"]

    ts = pd.to_datetime(timestamps, utc=True)
    d = np.sign(np.asarray(directions, dtype=np.float64)).astype(np.int8)
    in_win = (ts >= pd.Timestamp("2026-06-01", tz="UTC")) & (ts < pd.Timestamp("2026-11-01", tz="UTC"))
    mask = np.asarray(in_win, dtype=bool) & (d != 0)
    if not mask.any():
        return {f"+{lag}s": summarize_trades(np.array([], dtype=np.int8)) for lag in lags}

    nxt_ts = pd.DatetimeIndex(ts[mask]) + pd.Timedelta(minutes=5)
    ex = np.asarray(nxt_close, dtype=np.float64)[mask]
    op = np.asarray(nxt_open, dtype=np.float64)[mask]
    dd = d[mask]

    res: dict[str, dict[str, Any]] = {}
    for lag in lags:
        if lag == 0:
            entry = op
        else:
            # Convencao identica a latency_1s.py / latency_ag.py:
            # vela 1s aberta em nxt_ts + (lag-1)s fecha exatamente em nxt_ts + lag s
            entry = s1_series.reindex(nxt_ts + pd.Timedelta(seconds=lag - 1)).to_numpy(dtype=np.float64)
        ok = np.isfinite(entry) & np.isfinite(ex)
        win = np.where(dd[ok] == 1, ex[ok] > entry[ok], ex[ok] < entry[ok]).astype(np.int8)
        tie = (ex[ok] == entry[ok]).astype(np.int8)
        res[f"+{lag}s"] = summarize_trades(win, tie)
    return res


def load_raw_5m(sym: str) -> pd.DataFrame:
    """Carrega serie historica completa 2019-2026 de um ativo em history_max."""
    p = HIST_DIR / f"{sym}_5m.parquet"
    df = pd.read_parquet(p)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def build_symbol_sim10_frame(sym: str, use_cache: bool = True) -> pd.DataFrame:
    """Constroi (ou le de cache) o DataFrame causal completo 2019-2026 de um ativo."""
    from features import build_features
    from doctrine import doctrine_signals

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{sym}_sim10.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    is_crypto = sym.endswith("USDT")
    raw = load_raw_5m(sym)
    parts = []
    years = sorted(raw["timestamp"].dt.year.unique())
    for y in years:
        idx = np.where((raw["timestamp"].dt.year == y).to_numpy())[0]
        if len(idx) < 500:
            continue
        # 600 velas de aquecimento para EMAs/ATR/S-R/quantis 288
        lo = max(0, int(idx[0]) - 600)
        hi = min(len(raw), int(idx[-1]) + 2)
        blk = raw.iloc[lo:hi].reset_index(drop=True)
        f = build_features(blk[["timestamp", "open", "high", "low", "close", "volume"]].copy()).reset_index(drop=True)
        if is_crypto:
            for c in ("quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
                if c in blk.columns:
                    f[c] = blk[c].to_numpy(dtype=np.float64)
        f = add_sim10_window_features(f, include_lags=True)
        sig = doctrine_signals(f)
        f["doc_dir"] = sig["doc_dir"].to_numpy(dtype=np.int8)
        f["doc_n"] = sig["doc_n"].to_numpy(dtype=np.int8)
        f["doc_rng_mult"] = sig["doc_rng_mult"].to_numpy(dtype=np.float32)
        f["doc_mtf_align"] = sig["doc_mtf_align"].to_numpy(dtype=np.int8)
        f["doc_tag"] = sig["doc_tag"].astype(str).to_numpy()

        nxt_ts = f["timestamp"].shift(-1)
        nxt_o = f["open"].shift(-1)
        nxt_c = f["close"].shift(-1)
        f["nxt_open"] = nxt_o.to_numpy(dtype=np.float64)
        f["nxt_close"] = nxt_c.to_numpy(dtype=np.float64)
        f["y_up"] = (nxt_c > nxt_o).astype(np.int8)
        f["y_dn"] = (nxt_c < nxt_o).astype(np.int8)
        f["y_tie"] = (nxt_c == nxt_o).astype(np.int8)
        valid_next = (nxt_ts - f["timestamp"]) == pd.Timedelta(minutes=5)
        keep = (
            (f["timestamp"].dt.year == y)
            & valid_next
            & f["w10_contiguous"]
            & (f["bars_since_start"] >= 300)
        )
        sub = f.loc[keep].copy()

        # Mantem apenas colunas necessarias e compacta float64 -> float32 (exceto preco/target)
        drop_raw_price_levels = [
            "support_24", "resistance_24", "support_72", "resistance_72",
            "support_288", "resistance_288", "confirmed_swing_high", "confirmed_swing_low",
            "ema_9", "ema_21", "ema_50", "ema_200",
            "bb_upper_20_2", "bb_lower_20_2", "bb_upper_20_25", "bb_lower_20_25", "bb_mid",
            "m15_close", "m15_ema21", "h1_close", "h1_ema21",
            "ema_9_slope", "ema_21_slope", "ema_50_slope", "ema_200_slope",
            "m15_ema_slope", "h1_ema_slope", "body", "range", "upper_wick", "lower_wick",
            "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote",
        ]
        sub = sub.drop(columns=[c for c in drop_raw_price_levels if c in sub.columns])
        sub["year"] = np.int16(y)
        keep_f64 = {"open", "high", "low", "close", "nxt_open", "nxt_close"}
        for col in sub.columns:
            if col in keep_f64:
                continue
            if pd.api.types.is_float_dtype(sub[col]):
                sub[col] = sub[col].astype(np.float32)
            elif pd.api.types.is_bool_dtype(sub[col]):
                sub[col] = sub[col].astype(np.int8)
        sub["symbol"] = sym
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    if use_cache:
        out.to_parquet(cache_path, index=False)
    return out
