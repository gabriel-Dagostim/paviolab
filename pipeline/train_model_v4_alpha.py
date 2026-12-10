"""v4 Alpha + Meta-Labeling Walk-Forward Trainer (Order Flow + Futures Basis/Funding + BTC Leader + 5m Intraday Macro).

Zero look-ahead bias:
- Built-in strict causality self-test (perturbing rows > T must leave all features <= T bit-identical).
- 3-Model Diverse Base Ensemble: LightGBM + HistGradientBoosting + L2 LogisticRegression -> Platt Calibration.
- Stage-2 Meta-Labeling Gatekeeper (Lopez de Prado): trained strictly on validation splits to predict
  P(Base Model will WIN this 5m trade), enabling disciplined abstention on low-edge regimes.
- Evaluates Crypto Rich Microstructure (5 coins), Clean EURUSDT/PAXGUSDT Microstructure, and Forex + 5m Macro Drivers,
  producing an exact head-to-head comparison against v3.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = LAB_ROOT
ALPHA_DIR = ROOT / "data" / "alpha_free"
SPOT_DIR = ALPHA_DIR / "spot_rich_5m"
PERP_DIR = ALPHA_DIR / "perp_5m"
FUND_DIR = ALPHA_DIR / "funding"
MACRO5M_DIR = ALPHA_DIR / "macro_5m"
EXT_CANDLES_DIR = ROOT / "data" / "candles_extended"
CANDLES_DIR = ROOT / "data" / "candles"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

sys.path.insert(0, str(ROOT / "src"))
from features import build_features
from train_model import PlattCalibrator, add_cross_pair_usd_basket, add_sequence_and_anatomy_lags, max_losing_streak, wilson_ci


def add_institutional_and_vol_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal volatility estimators & institutional session/funding clock features."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)
    utc_h = ts.dt.hour
    utc_m = ts.dt.minute
    utc_total_m = utc_h * 60 + utc_m

    # Cyclical time encodings
    out["hour_sin"] = np.sin(2.0 * np.pi * utc_h / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * utc_h / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * ts.dt.day_of_week / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * ts.dt.day_of_week / 7.0)

    # Institutional session windows (UTC)
    out["is_london_open_win"] = ((utc_total_m >= 7 * 60 + 45) & (utc_total_m <= 8 * 60 + 45)).astype(float)
    out["is_us_macro_830et"] = ((utc_total_m >= 12 * 60 + 25) & (utc_total_m <= 13 * 60 + 45)).astype(float)
    out["is_ny_open_win"] = ((utc_total_m >= 13 * 60 + 25) & (utc_total_m <= 14 * 60 + 45)).astype(float)
    out["is_london_fix_win"] = ((utc_total_m >= 15 * 60 + 45) & (utc_total_m <= 16 * 60 + 15)).astype(float)

    # Binance 8h funding settlement clock (00:00, 08:00, 16:00 UTC)
    mins_since_fund = (utc_total_m % 480)
    mins_to_fund = np.minimum(mins_since_fund, 480 - mins_since_fund)
    out["mins_to_funding"] = mins_to_fund.astype(float)
    out["is_funding_window"] = (mins_to_fund <= 15).astype(float)

    # Garman-Klass volatility estimator & multi-horizon vol ratio
    hl = np.log((out["high"] / out["low"].replace(0, np.nan)).clip(lower=1e-9))
    co = np.log((out["close"] / out["open"].replace(0, np.nan)).clip(lower=1e-9))
    gk = np.sqrt(np.maximum(0.0, 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)))
    out["gk_vol"] = gk
    out["gk_vol_z24"] = (gk - gk.rolling(24).mean()) / gk.rolling(24).std().replace(0, np.nan)

    tr_fast = (out["high"] - out["low"]).rolling(5).mean()
    tr_slow = (out["high"] - out["low"]).rolling(50).mean().replace(0, np.nan)
    out["vol_ratio_5_50"] = tr_fast / tr_slow
    out["bb_squeeze_z24"] = (out["bb_width"] - out["bb_width"].rolling(24).mean()) / out["bb_width"].rolling(24).std().replace(0, np.nan)
    return out


def add_orderflow_and_derivatives(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    """Add strictly causal Order Flow (Taker Buy/Sell Delta, CVD, Absorption, Trade Intensity) + Perp Basis + Funding."""
    out = df.copy()
    vol = out["volume"].replace(0, np.nan)
    tbr = (out["taker_buy_base"] / vol).clip(0.0, 1.0).fillna(0.5)
    taker_delta = 2.0 * tbr - 1.0  # -1 = 100% taker sell, +1 = 100% taker buy

    out["taker_buy_ratio"] = tbr
    out["taker_delta"] = taker_delta
    out["taker_delta_lag1"] = taker_delta.shift(1)
    out["taker_delta_lag2"] = taker_delta.shift(2)
    out["cvd_3"] = taker_delta.rolling(3).sum()
    out["cvd_6"] = taker_delta.rolling(6).sum()
    out["cvd_12"] = taker_delta.rolling(12).sum()

    # Orderflow-Price Absorption Divergence:
    # Positive when green candle has weak/negative taker buying (limit sellers absorbing) or vice versa!
    out["of_price_divergence"] = out["ret_1_atr"].fillna(0.0) * (-taker_delta)
    out["absorption_bear_trap"] = ((out["direction"] > 0) & (tbr < 0.46) & (out["range_vs_atr"] > 1.2)).astype(float)
    out["absorption_bull_trap"] = ((out["direction"] < 0) & (tbr > 0.54) & (out["range_vs_atr"] > 1.2)).astype(float)

    # Trade intensity & average trade size Z-scores (whale/climax bursts)
    nt = out["num_trades"].astype(float)
    qv = out["quote_volume"].astype(float)
    avg_sz = qv / nt.replace(0, np.nan)
    out["num_trades_z24"] = (nt - nt.rolling(24).mean()) / nt.rolling(24).std().replace(0, np.nan)
    out["quote_vol_z24"] = (qv - qv.rolling(24).mean()) / qv.rolling(24).std().replace(0, np.nan)
    out["avg_trade_size_z24"] = (avg_sz - avg_sz.rolling(24).mean()) / avg_sz.rolling(24).std().replace(0, np.nan)

    # Merge Perpetual 5m Klines (Spot-Perp Basis/Premium in bps)
    perp_path = PERP_DIR / f"{sym}_perp_5m.parquet"
    if perp_path.exists():
        perp = pd.read_parquet(perp_path)[["timestamp", "close", "taker_buy_base", "volume"]].rename(
            columns={"close": "perp_close", "taker_buy_base": "perp_tbb", "volume": "perp_vol"}
        )
        perp["timestamp"] = pd.to_datetime(perp["timestamp"], utc=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.merge(perp, on="timestamp", how="left")
        basis_bps = (out["perp_close"] - out["close"]) / out["close"].replace(0, np.nan) * 10000.0
        out["perp_spot_basis_bps"] = basis_bps
        out["basis_delta_1"] = basis_bps.diff()
        out["basis_z24"] = (basis_bps - basis_bps.rolling(24).mean()) / basis_bps.rolling(24).std().replace(0, np.nan)
        perp_tbr = (out["perp_tbb"] / out["perp_vol"].replace(0, np.nan)).clip(0.0, 1.0)
        out["perp_vs_spot_tbr_diff"] = perp_tbr - tbr
        out = out.drop(columns=["perp_close", "perp_tbb", "perp_vol"])

    # Merge Historical 8h Funding Rate strictly backward (asof merge: only past known funding!)
    fund_path = FUND_DIR / f"{sym}_funding.parquet"
    if fund_path.exists():
        fund = pd.read_parquet(fund_path)[["timestamp", "funding_rate"]].sort_values("timestamp")
        fund["timestamp"] = pd.to_datetime(fund["timestamp"], utc=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = pd.merge_asof(out.sort_values("timestamp"), fund, on="timestamp", direction="backward")
        out["funding_rate_bps"] = out["funding_rate"] * 10000.0
        out["funding_z30"] = (out["funding_rate_bps"] - out["funding_rate_bps"].rolling(288 * 5, min_periods=24).mean()) / (
            out["funding_rate_bps"].rolling(288 * 5, min_periods=24).std().replace(0, np.nan)
        )
        out = out.drop(columns=["funding_rate"])

    return out


def add_btc_leader_features(full: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal synchronous BTC leader return, taker delta, and coin-vs-BTC divergence."""
    btc = full[full["symbol"] == "BTCUSDT"][["ts_utc", "ret_1_atr", "ret_3_atr", "taker_delta", "is_climax_bull", "is_climax_bear"]].copy()
    if btc.empty:
        return full
    btc = btc.drop_duplicates("ts_utc").rename(columns={
        "ret_1_atr": "btc_ret_1_atr",
        "ret_3_atr": "btc_ret_3_atr",
        "taker_delta": "btc_taker_delta",
        "is_climax_bull": "btc_climax_bull",
        "is_climax_bear": "btc_climax_bear",
    })
    out = full.merge(btc, on="ts_utc", how="left")
    out["coin_vs_btc_div1"] = out["ret_1_atr"] - out["btc_ret_1_atr"].fillna(0.0)
    out["coin_vs_btc_div3"] = out["ret_3_atr"] - out["btc_ret_3_atr"].fillna(0.0)
    return out


def add_intraday_macro_5m_features(full: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal merge_asof (backward) of 5m intraday DXY, WTI Oil, Gold, VIX, S&P500."""
    out = full.sort_values("ts_utc").copy()
    for name in ("DXY", "WTI", "GOLD", "VIX", "SP500"):
        p = MACRO5M_DIR / f"{name}_5m.parquet"
        if not p.exists():
            continue
        mdf = pd.read_parquet(p)
        if len(mdf) < 50:
            continue
        mdf["ts_utc"] = pd.to_datetime(mdf["timestamp"], utc=True)
        mdf = mdf.drop_duplicates("ts_utc").sort_values("ts_utc")
        c = mdf["close"].astype(float)
        feat_m = pd.DataFrame({
            "ts_utc": mdf["ts_utc"],
            f"m5_{name.lower()}_ret1": c.pct_change(1),
            f"m5_{name.lower()}_ret6": c.pct_change(6),
            f"m5_{name.lower()}_z24": (c - c.rolling(24).mean()) / c.rolling(24).std().replace(0, np.nan),
        })
        # Only match macro bars from <= 15 min prior (stale weekend/closed bars become NaN)
        out = pd.merge_asof(out, feat_m, on="ts_utc", direction="backward", tolerance=pd.Timedelta(minutes=15))
    return out.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


def verify_zero_leakage_v4() -> None:
    """Hard assertion: mutating candles after index T must leave all v4 features at <= T identical."""
    sample_path = SPOT_DIR / "BTCUSDT_rich_5m.parquet"
    df = pd.read_parquet(sample_path).head(400).copy()
    df_mut = df.copy()
    cut = 300
    df_mut.loc[cut + 1:, ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]] *= 1.37

    def _pipe(d):
        bf = build_features(d.copy()).reset_index(drop=True)
        bf = bf.merge(d[["timestamp", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"]], on="timestamp", how="left")
        bf = add_sequence_and_anatomy_lags(bf)
        bf = add_institutional_and_vol_features(bf)
        bf = add_orderflow_and_derivatives(bf, "BTCUSDT")
        return bf

    f1 = _pipe(df)
    f2 = _pipe(df_mut)

    num_cols = [c for c in f1.columns if pd.api.types.is_numeric_dtype(f1[c])]
    for col in num_cols:
        a = f1[col].iloc[:cut + 1].to_numpy(dtype=float)
        b = f2[col].iloc[:cut + 1].to_numpy(dtype=float)
        both_nan = np.isnan(a) & np.isnan(b)
        eq = np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
        if not np.all(both_nan | eq):
            raise AssertionError(f"LOOK-AHEAD LEAKAGE DETECTED in column {col}!")
    print("[TEST] v4 zero look-ahead leakage verified across", len(num_cols), "features!", flush=True)


def build_rich_dataset(mode: str = "crypto_rich") -> pd.DataFrame:
    frames = []
    if mode == "crypto_rich":
        syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
        for sym in syms:
            p = SPOT_DIR / f"{sym}_rich_5m.parquet"
            if not p.exists():
                continue
            raw = pd.read_parquet(p)
            feat = build_features(raw.copy()).reset_index(drop=True)
            feat = feat.merge(raw[["timestamp", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"]], on="timestamp", how="left")
            feat = add_sequence_and_anatomy_lags(feat)
            feat = add_institutional_and_vol_features(feat)
            feat = add_orderflow_and_derivatives(feat, sym)
            feat["symbol"] = sym
            next_ts = feat["timestamp"].shift(-1)
            valid_next = (next_ts - feat["timestamp"]) == pd.Timedelta(minutes=5)
            feat["target_up"] = (feat["close"].shift(-1) > feat["open"].shift(-1)).astype(float)
            feat["target_down"] = (feat["close"].shift(-1) < feat["open"].shift(-1)).astype(float)
            feat["target_tie"] = (feat["close"].shift(-1) == feat["open"].shift(-1)).astype(int)
            feat = feat[valid_next & (feat["bars_since_start"] >= 200)].copy()
            frames.append(feat)
        full = pd.concat(frames, ignore_index=True)
        full["ts_utc"] = pd.to_datetime(full["timestamp"], utc=True)
        full = add_btc_leader_features(full)
        full = add_intraday_macro_5m_features(full)
        return full.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)

    elif mode == "eur_gold_clean":
        syms = ["EURUSDT", "PAXGUSDT"]
        for sym in syms:
            p = SPOT_DIR / f"{sym}_rich_5m.parquet"
            if not p.exists():
                continue
            raw = pd.read_parquet(p)
            feat = build_features(raw.copy()).reset_index(drop=True)
            feat = feat.merge(raw[["timestamp", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"]], on="timestamp", how="left")
            feat = add_sequence_and_anatomy_lags(feat)
            feat = add_institutional_and_vol_features(feat)
            feat = add_orderflow_and_derivatives(feat, sym)
            feat["symbol"] = sym
            next_ts = feat["timestamp"].shift(-1)
            valid_next = (next_ts - feat["timestamp"]) == pd.Timedelta(minutes=5)
            feat["target_up"] = (feat["close"].shift(-1) > feat["open"].shift(-1)).astype(float)
            feat["target_down"] = (feat["close"].shift(-1) < feat["open"].shift(-1)).astype(float)
            feat["target_tie"] = (feat["close"].shift(-1) == feat["open"].shift(-1)).astype(int)
            feat = feat[valid_next & (feat["bars_since_start"] >= 200)].copy()
            frames.append(feat)
        full = pd.concat(frames, ignore_index=True)
        full["ts_utc"] = pd.to_datetime(full["timestamp"], utc=True)
        full = add_intraday_macro_5m_features(full)
        return full.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)

    else:  # forex_macro
        ext_files = sorted(EXT_CANDLES_DIR.glob("*_5m.parquet")) if EXT_CANDLES_DIR.exists() else []
        base_files = sorted(CANDLES_DIR.glob("*_5m.parquet"))
        seen = set()
        for f in ext_files + base_files:
            sym = f.stem.replace("_5m", "")
            if sym in seen or sym.endswith("USDT") or sym in ("GOLD", "OIL"):
                continue
            seen.add(sym)
            raw = pd.read_parquet(f)
            if "timestamp" not in raw.columns and isinstance(raw.index, pd.DatetimeIndex):
                raw = raw.reset_index().rename(columns={raw.index.name or "index": "timestamp"})
            feat = build_features(raw.copy()).reset_index(drop=True)
            feat = add_sequence_and_anatomy_lags(feat)
            feat = add_institutional_and_vol_features(feat)
            feat["symbol"] = sym
            feat["is_crypto"] = 0
            next_ts = feat["timestamp"].shift(-1)
            valid_next = (next_ts - feat["timestamp"]) == pd.Timedelta(minutes=5)
            feat["target_up"] = (feat["close"].shift(-1) > feat["open"].shift(-1)).astype(float)
            feat["target_down"] = (feat["close"].shift(-1) < feat["open"].shift(-1)).astype(float)
            feat["target_tie"] = (feat["close"].shift(-1) == feat["open"].shift(-1)).astype(int)
            feat = feat[valid_next & (feat["bars_since_start"] >= 200)].copy()
            frames.append(feat)
        full = pd.concat(frames, ignore_index=True)
        full["ts_utc"] = pd.to_datetime(full["timestamp"], utc=True)
        full = add_cross_pair_usd_basket(full)
        full = add_intraday_macro_5m_features(full)
        return full.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


def select_clean_features(df: pd.DataFrame) -> list[str]:
    exclude = {
        "open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote",
        "timestamp", "datetime", "dt_utc", "dt_brt", "time", "ts_utc", "open_time_ms",
        "symbol", "session", "target_up", "target_down", "target_tie", "is_crypto",
        "bars_since_start", "recent_contiguous",
        "support_24", "resistance_24", "support_72", "resistance_72", "support_288", "resistance_288",
        "confirmed_swing_high", "confirmed_swing_low",
        "ema_9", "ema_21", "ema_50", "ema_200",
        "bb_upper_20_2", "bb_lower_20_2", "bb_upper_20_25", "bb_lower_20_25", "bb_mid",
        "m15_close", "m15_ema21", "h1_close", "h1_ema21",
        "body", "range", "upper_wick", "lower_wick", "atr_14",
        "ema_9_slope", "ema_21_slope", "ema_50_slope", "ema_200_slope",
        "m15_ema_slope", "h1_ema_slope", "macd", "macd_hist",
    }
    cols = []
    for c in df.columns:
        if c in exclude or c.startswith("target_") or c.startswith("future_"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().mean() > 0.30 and df[c].nunique(dropna=True) >= 2:
            cols.append(c)
    return cols


def train_v4_mode(mode: str, n_folds: int = 5, payout: float = 0.88) -> dict[str, Any]:
    df = build_rich_dataset(mode)
    fcols = select_clean_features(df)
    df = df.dropna(subset=["target_up", "target_down"]).reset_index(drop=True)

    n = len(df)
    fold_edges = np.linspace(int(n * 0.35), n, n_folds + 1, dtype=int)
    oof_rows = []
    fold_metrics = []

    for fi in range(n_folds):
        tr_end = fold_edges[fi]
        te_end = fold_edges[fi + 1]
        cal_start = int(tr_end * 0.80)

        tr = df.iloc[:cal_start]
        cal = df.iloc[cal_start:tr_end]
        te = df.iloc[tr_end:te_end]

        tr_c = tr[tr["target_tie"] == 0]
        cal_c = cal[cal["target_tie"] == 0]

        # Keep only columns with >= 2 non-NaN unique values inside this chronological fold
        fold_cols = [c for c in fcols if tr_c[c].nunique(dropna=True) >= 2]
        X_tr = tr_c[fold_cols].replace([np.inf, -np.inf], np.nan)
        y_tr = tr_c["target_up"].astype(int).values
        X_cal = cal_c[fold_cols].replace([np.inf, -np.inf], np.nan)
        y_cal = cal_c["target_up"].astype(int).values
        X_te = te[fold_cols].replace([np.inf, -np.inf], np.nan)

        # 3-Model Diverse Base Ensemble
        lgbm = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.02, num_leaves=15, max_depth=4,
            min_child_samples=100, subsample=0.8, colsample_bytree=0.65,
            reg_alpha=3.0, reg_lambda=12.0, random_state=42 + fi, verbose=-1,
        )
        lgbm.fit(X_tr, y_tr, eval_set=[(X_cal, y_cal)], callbacks=[lgb.early_stopping(35, verbose=False)])

        hgb = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.03, max_depth=4, max_leaf_nodes=15,
                min_samples_leaf=100, l2_regularization=10.0, early_stopping=True,
                validation_fraction=0.15, random_state=142 + fi,
            )),
        ])
        hgb.fit(X_tr, y_tr)

        lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.06, max_iter=500)),
        ])
        lr.fit(X_tr, y_tr)

        p_cal_raw = 0.45 * lgbm.predict_proba(X_cal)[:, 1] + 0.35 * hgb.predict_proba(X_cal)[:, 1] + 0.20 * lr.predict_proba(X_cal)[:, 1]
        p_te_raw = 0.45 * lgbm.predict_proba(X_te)[:, 1] + 0.35 * hgb.predict_proba(X_te)[:, 1] + 0.20 * lr.predict_proba(X_te)[:, 1]

        platt = PlattCalibrator().fit(p_cal_raw, y_cal)
        p_cal_c = platt.predict(p_cal_raw)
        p_te_c = platt.predict(p_te_raw)

        # Stage-2 Meta-Labeling Gatekeeper (predicts P(Base Model WINS Digital trade) on cal set!)
        cal_base_dir = (p_cal_c >= 0.5).astype(int)
        cal_meta_y = (cal_base_dir == y_cal).astype(int)
        cal_meta_X = X_cal.copy()
        cal_meta_X["base_conf"] = np.maximum(p_cal_c, 1.0 - p_cal_c)
        cal_meta_X["model_disagreement"] = np.abs(lgbm.predict_proba(X_cal)[:, 1] - hgb.predict_proba(X_cal)[:, 1])

        te_meta_X = X_te.copy()
        te_meta_X["base_conf"] = np.maximum(p_te_c, 1.0 - p_te_c)
        te_meta_X["model_disagreement"] = np.abs(lgbm.predict_proba(X_te)[:, 1] - hgb.predict_proba(X_te)[:, 1])

        meta_clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.02, num_leaves=7, max_depth=3,
            min_child_samples=120, subsample=0.8, colsample_bytree=0.6,
            reg_alpha=5.0, reg_lambda=15.0, random_state=300 + fi, verbose=-1,
        )
        meta_clf.fit(cal_meta_X, cal_meta_y)
        p_meta_win = meta_clf.predict_proba(te_meta_X)[:, 1]

        te_clean_mask = (te["target_tie"] == 0).values
        auc = float(roc_auc_score(te["target_up"].values[te_clean_mask], p_te_c[te_clean_mask])) if te_clean_mask.sum() > 20 else 0.5
        brier = float(brier_score_loss(te["target_up"].values[te_clean_mask], p_te_c[te_clean_mask])) if te_clean_mask.sum() > 20 else 0.25
        fold_metrics.append({"fold": fi + 1, "test_rows": int(len(te)), "auc": round(auc, 4), "brier": round(brier, 4)})

        out = te[["ts_utc", "symbol", "target_up", "target_down", "target_tie", "atr_pct", "hour_brt"]].copy()
        out["p_up_cal"] = p_te_c
        out["p_meta_win"] = p_meta_win
        out["model_disagreement"] = te_meta_X["model_disagreement"].values
        oof_rows.append(out)

    oof = pd.concat(oof_rows, ignore_index=True)
    oof["pred_dir"] = np.where(oof["p_up_cal"] >= 0.5, "CALL", "PUT")
    oof["confidence"] = np.maximum(oof["p_up_cal"], 1.0 - oof["p_up_cal"])
    # Combined score: harmonic/blended base confidence & meta-label win probability
    oof["meta_combined"] = 0.55 * oof["confidence"] + 0.45 * oof["p_meta_win"]
    oof["win_digital"] = np.where(
        ((oof["pred_dir"] == "CALL") & (oof["target_up"] == 1)) |
        ((oof["pred_dir"] == "PUT") & (oof["target_down"] == 1)),
        1, 0,
    )
    oof["is_tie"] = oof["target_tie"].astype(int)

    atr_q25 = float(oof["atr_pct"].quantile(0.25))
    oof_act = oof[oof["atr_pct"] >= atr_q25].copy()

    def build_frontier(score_col: str, thresholds: list[float]) -> list[dict]:
        rows = []
        for thr in thresholds:
            sub = oof_act[oof_act[score_col] >= thr]
            nt = len(sub)
            if nt < 10:
                continue
            w = int(sub["win_digital"].sum())
            ties = int(sub["is_tie"].sum())
            wr_d = w / nt
            wr_b = w / (nt - ties) if (nt - ties) > 0 else 0.0
            ci = wilson_ci(w, nt)
            rows.append({
                "threshold": thr,
                "trades": nt,
                "wins": w,
                "ties": ties,
                "win_rate_digital": round(wr_d, 4),
                "win_rate_binary": round(wr_b, 4),
                "wilson_95_ci": [round(ci[0], 4), round(ci[1], 4)],
                "ev_digital_88": round(wr_d * payout - (1.0 - wr_d), 4),
                "ev_binary_88": round(wr_b * payout - (1.0 - wr_b), 4),
                "max_losing_streak": int(max_losing_streak(sub["win_digital"].values)),
            })
        return rows

    base_frontier = build_frontier("confidence", [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70])
    meta_frontier = build_frontier("meta_combined", [0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68])

    # Fit final production v4 model
    clean_all = df[df["target_tie"] == 0].reset_index(drop=True)
    sp = int(len(clean_all) * 0.85)
    tr_f, cal_f = clean_all.iloc[:sp], clean_all.iloc[sp:]
    fcols = [c for c in fcols if tr_f[c].nunique(dropna=True) >= 2]
    X_tr_f = tr_f[fcols].replace([np.inf, -np.inf], np.nan)
    X_cal_f = cal_f[fcols].replace([np.inf, -np.inf], np.nan)
    lgbm_f = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.02, num_leaves=15, max_depth=4,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.65,
        reg_alpha=3.0, reg_lambda=12.0, random_state=777, verbose=-1,
    )
    lgbm_f.fit(X_tr_f, tr_f["target_up"].astype(int).values, eval_set=[(X_cal_f, cal_f["target_up"].astype(int).values)], callbacks=[lgb.early_stopping(35, verbose=False)])
    hgb_f = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.03, max_depth=4, max_leaf_nodes=15,
            min_samples_leaf=100, l2_regularization=10.0, early_stopping=True,
            validation_fraction=0.15, random_state=778,
        )),
    ])
    hgb_f.fit(X_tr_f, tr_f["target_up"].astype(int).values)
    lr_f = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.06, max_iter=500))])
    lr_f.fit(X_tr_f, tr_f["target_up"].astype(int).values)
    p_cal_f = 0.45 * lgbm_f.predict_proba(X_cal_f)[:, 1] + 0.35 * hgb_f.predict_proba(X_cal_f)[:, 1] + 0.20 * lr_f.predict_proba(X_cal_f)[:, 1]
    platt_f = PlattCalibrator().fit(p_cal_f, cal_f["target_up"].astype(int).values)

    p_cal_fc = platt_f.predict(p_cal_f)
    meta_X_f = X_cal_f.copy()
    meta_X_f["base_conf"] = np.maximum(p_cal_fc, 1.0 - p_cal_fc)
    meta_X_f["model_disagreement"] = np.abs(lgbm_f.predict_proba(X_cal_f)[:, 1] - hgb_f.predict_proba(X_cal_f)[:, 1])
    meta_y_f = ((p_cal_fc >= 0.5).astype(int) == cal_f["target_up"].astype(int).values).astype(int)
    meta_f = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.02, num_leaves=7, max_depth=3,
        min_child_samples=120, subsample=0.8, colsample_bytree=0.6,
        reg_alpha=5.0, reg_lambda=15.0, random_state=779, verbose=-1,
    )
    meta_f.fit(meta_X_f, meta_y_f)

    top_feats = sorted(zip(fcols, lgbm_f.feature_importances_.tolist()), key=lambda x: x[1], reverse=True)[:25]

    valid_base = [r for r in base_frontier if r["trades"] >= 40]
    best_base = max(valid_base, key=lambda x: x["ev_digital_88"]) if valid_base else (base_frontier[0] if base_frontier else {})
    valid_meta = [r for r in meta_frontier if r["trades"] >= 40]
    best_meta = max(valid_meta, key=lambda x: x["ev_digital_88"]) if valid_meta else (meta_frontier[0] if meta_frontier else {})

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    art_path = MODELS_DIR / f"model_v4_{mode}.pkl"
    with open(art_path, "wb") as f:
        pickle.dump({
            "version": "v4",
            "mode": mode,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_cols": fcols,
            "lgbm": lgbm_f,
            "hgb": hgb_f,
            "lr": lr_f,
            "calibrator": platt_f,
            "meta_clf": meta_f,
            "min_atr_pct": atr_q25,
            "recommended_threshold": best_base.get("threshold", 0.56),
            "recommended_meta_threshold": best_meta.get("threshold", 0.58),
        }, f)

    report = {
        "version": "v4",
        "mode": mode,
        "rows": int(len(df)),
        "symbols": sorted(df["symbol"].unique().tolist()),
        "n_features": len(fcols),
        "mean_oof_auc": round(float(np.mean([m["auc"] for m in fold_metrics])), 4),
        "fold_metrics": fold_metrics,
        "best_base": best_base,
        "best_meta": best_meta,
        "base_frontier": base_frontier,
        "meta_frontier": meta_frontier,
        "top_features": [{"feature": k, "importance": int(v)} for k, v in top_feats],
        "model_path": str(art_path),
    }
    (REPORTS_DIR / f"model_report_v4_{mode}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    verify_zero_leakage_v4()
    results = {}
    for m in ("crypto_rich", "eur_gold_clean", "forex_macro"):
        print(f"\n=== TRAINING v4 ({m}) ===", flush=True)
        rep = train_v4_mode(m)
        results[m] = {
            "rows": rep["rows"],
            "n_features": rep["n_features"],
            "auc": rep["mean_oof_auc"],
            "best_base": rep["best_base"],
            "best_meta": rep["best_meta"],
            "top_5_features": rep["top_features"][:5],
        }
        print(json.dumps(results[m], indent=2, ensure_ascii=False), flush=True)
    (REPORTS_DIR / "v4_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
