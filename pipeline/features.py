"""Features M5 causais. O índice é abertura; a linha só está disponível após 5 min."""
from __future__ import annotations

from collections import deque
from datetime import timezone, timedelta

import numpy as np
import pandas as pd

BRT = timezone(timedelta(hours=-3))


def rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    result = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    result = result.mask((loss == 0) & (gain > 0), 100)
    return result.mask((loss == 0) & (gain == 0), 50)


def support_resistance(df, output):
    high, low, close, atr = (df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy(),
                             output["atr_14"].to_numpy())
    swing_high, swing_low = output["confirmed_swing_high"].to_numpy(), output["confirmed_swing_low"].to_numpy()
    for window in (24, 72, 288):
        values = np.full((len(df), 6), np.nan)
        highs, lows = deque(), deque()
        for i in range(len(df)):
            if np.isfinite(swing_high[i]):
                highs.append((i - 2, swing_high[i]))
            if np.isfinite(swing_low[i]):
                lows.append((i - 2, swing_low[i]))
            first = max(0, i - window + 1)
            while highs and highs[0][0] < first:
                highs.popleft()
            while lows and lows[0][0] < first:
                lows.popleft()
            if not np.isfinite(atr[i]) or atr[i] <= 0:
                continue
            supports = [level for _, level in lows if level <= close[i]]
            resistances = [level for _, level in highs if level >= close[i]]
            if supports:
                level = max(supports)
                values[i, 0] = level
                values[i, 2] = (close[i] - level) / atr[i]
                values[i, 4] = np.count_nonzero(np.abs(low[first:i + 1] - level) <= 0.2 * atr[i])
            if resistances:
                level = min(resistances)
                values[i, 1] = level
                values[i, 3] = (level - close[i]) / atr[i]
                values[i, 5] = np.count_nonzero(np.abs(high[first:i + 1] - level) <= 0.2 * atr[i])
        for column, name in enumerate(("support", "resistance", "support_dist_atr", "resistance_dist_atr",
                                        "support_touches", "resistance_touches")):
            output[f"{name}_{window}"] = values[:, column]


def add_timeframe(df, output, rule, prefix, expected_count):
    # Rótulo à direita é o instante de fechamento, não a abertura do agregado.
    grouped = df.resample(rule, closed="left", label="right", origin="start_day")
    higher = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    count = grouped.close.count()
    higher = higher.loc[count == expected_count].copy()
    ema = higher.close.ewm(span=21, adjust=False, min_periods=21).mean()
    context = pd.DataFrame({f"{prefix}_close": higher.close, f"{prefix}_ema21": ema,
                            f"{prefix}_ema_slope": ema.diff(),
                            f"{prefix}_trend": (higher.close > ema).astype(float).where(ema.notna()),
                            f"{prefix}_rsi14": rsi(higher.close, 14)})
    availability = df.index + pd.Timedelta(minutes=5)
    aligned = context.reindex(availability, method="ffill")
    for column in aligned:
        output[column] = aligned[column].to_numpy()


def build_features(candles):
    if not isinstance(candles.index, pd.DatetimeIndex) and "timestamp" in candles:
        candles = candles.copy()
        candles.index = pd.DatetimeIndex(pd.to_datetime(candles["timestamp"], utc=True), name="timestamp")
    if not isinstance(candles.index, pd.DatetimeIndex) or candles.index.tz is None:
        raise ValueError("Índice datetime com timezone é obrigatório")
    if candles.index.hasnans or not candles.index.is_monotonic_increasing or candles.index.has_duplicates:
        raise ValueError("Candles precisam ser ordenados e únicos")
    df = candles[["open", "high", "low", "close", "volume"]].astype(float)
    df.index = df.index.tz_convert("UTC")
    opening, high, low, close = df.open, df.high, df.low, df.close
    body = (close - opening).abs()
    candle_range = high - low
    denominator = candle_range.replace(0, np.nan)
    upper = high - pd.concat([opening, close], axis=1).max(axis=1)
    lower = pd.concat([opening, close], axis=1).min(axis=1) - low
    previous_close = close.shift()
    true_range = pd.concat([candle_range, (high - previous_close).abs(),
                            (low - previous_close).abs()], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    safe_atr = atr.replace(0, np.nan)
    f = {"body": body, "range": candle_range, "upper_wick": upper, "lower_wick": lower,
         "body_ratio": (body / denominator).fillna(0), "upper_wick_ratio": (upper / denominator).fillna(0),
         "lower_wick_ratio": (lower / denominator).fillna(0), "direction": np.sign(close - opening),
         "atr_14": atr, "atr_pct": atr / close, "body_vs_atr": body / safe_atr}
    bull, bear = close > opening, close < opening
    doji = (body / denominator).le(0.1) | candle_range.eq(0)
    bull_pin = (lower / denominator).ge(0.6) & (upper / denominator).le(0.15) & (body / denominator).le(0.35)
    bear_pin = (upper / denominator).ge(0.6) & (lower / denominator).le(0.15) & (body / denominator).le(0.35)
    f.update(hammer=bull_pin & (close < close.shift(3)), shooting_star=bear_pin & (close > close.shift(3)),
             pin_bar_bull=bull_pin, pin_bar_bear=bear_pin, doji=doji,
             bullish_engulfing=bull & bear.shift(fill_value=False) & (opening <= close.shift()) & (close >= opening.shift()),
             bearish_engulfing=bear & bull.shift(fill_value=False) & (opening >= close.shift()) & (close <= opening.shift()),
             marubozu_bull=bull & (body / denominator).ge(0.9),
             marubozu_bear=bear & (body / denominator).ge(0.9),
             inside_bar=(high < high.shift()) & (low > low.shift()),
             outside_bar=(high > high.shift()) & (low < low.shift()),
             morning_star=bear.shift(2, fill_value=False) & (body.shift() <= body.shift(2) * 0.35)
             & bull & (close > (opening.shift(2) + close.shift(2)) / 2),
             evening_star=bull.shift(2, fill_value=False) & (body.shift() <= body.shift(2) * 0.35)
             & bear & (close < (opening.shift(2) + close.shift(2)) / 2),
             three_consecutive_bull=bull & bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False),
             three_consecutive_bear=bear & bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False),
             wick_rejection_high=(upper / denominator).ge(0.5) & (close < (high + low) / 2),
             wick_rejection_low=(lower / denominator).ge(0.5) & (close > (high + low) / 2))
    for period in (9, 21, 50, 200):
        ema = close.ewm(span=period, adjust=False, min_periods=period).mean()
        f[f"ema_{period}"] = ema
        f[f"ema_{period}_slope"] = ema.diff()
        f[f"ema_{period}_slope_atr"] = ema.diff() / safe_atr
        f[f"dist_ema_{period}_atr"] = (close - ema) / safe_atr
    f["rsi_7"], f["rsi_14"] = rsi(close, 7), rsi(close, 14)
    minimum, maximum = low.rolling(14).min(), high.rolling(14).max()
    f["stoch_k"] = 100 * (close - minimum) / (maximum - minimum).replace(0, np.nan)
    f["stoch_d"] = f["stoch_k"].rolling(3).mean()
    typical = (high + low + close) / 3
    mean = typical.rolling(14).mean()
    deviation = typical.rolling(14).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    f["cci_14"] = (typical - mean) / (0.015 * deviation.replace(0, np.nan))
    bb_mean, bb_std = close.rolling(20).mean(), close.rolling(20).std(ddof=0)
    for suffix, multiplier in (("2", 2), ("25", 2.5)):
        f[f"bb_upper_20_{suffix}"] = bb_mean + multiplier * bb_std
        f[f"bb_lower_20_{suffix}"] = bb_mean - multiplier * bb_std
    f["bb_mid"] = bb_mean
    f["bb_pos"] = (close - f["bb_lower_20_2"]) / (4 * bb_std).replace(0, np.nan)
    f["bb_width"] = 4 * bb_std / bb_mean
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.)
    minus_dm = down.where((down > up) & (down > 0), 0.)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / safe_atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / safe_atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    f["adx_14"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["macd"] = close.ewm(span=12, adjust=False, min_periods=12).mean() - close.ewm(span=26, adjust=False, min_periods=26).mean()
    f["macd_hist"] = f["macd"] - f["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    pivot_high = (high.shift(2) > high.shift(3)) & (high.shift(2) > high.shift(4)) & (high.shift(2) >= high.shift(1)) & (high.shift(2) >= high)
    pivot_low = (low.shift(2) < low.shift(3)) & (low.shift(2) < low.shift(4)) & (low.shift(2) <= low.shift(1)) & (low.shift(2) <= low)
    f["confirmed_swing_high"], f["confirmed_swing_low"] = high.shift(2).where(pivot_high), low.shift(2).where(pivot_low)
    support_resistance(df, f)
    add_timeframe(df, f, "15min", "m15", 3)
    add_timeframe(df, f, "1h", "h1", 12)
    signal_time = (df.index + pd.Timedelta(minutes=5)).tz_convert(BRT)
    hour, minute = signal_time.hour, signal_time.minute
    f.update(hour_brt=hour, minute=minute, dow=signal_time.day_of_week,
             session=np.select([hour < 4, hour < 9, hour < 13, hour < 18],
                               ["asia", "london_open", "london_ny_overlap", "ny"], default="late_night"),
             full_hour=minute == 0, half_hour=minute == 30,
             bars_since_start=np.arange(len(df)),
             recent_contiguous=df.index.to_series().diff().eq(pd.Timedelta(minutes=5)).rolling(4).sum().eq(4))
    result = pd.concat([df, pd.DataFrame(f, index=df.index)], axis=1)
    result["timestamp"] = df.index
    return result
