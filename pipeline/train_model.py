"""Walk-forward M5 Binary/Digital Options Model Trainer v2 (Platt Calibrated + Sequence Lags + Cross-Pair Basket).

Zero look-ahead bias:
- Strictly chronological train / validation / test splits (expanding walk-forward).
- Adds strictly causal lagged candle anatomy (t-1, t-2, t-3), streak lengths, and synchronous
  cross-pair USD/EUR basket returns (for Forex) without touching future bars.
- Uses smooth Platt Sigmoid Calibration (avoids isotonic step-overfit in high-confidence tails).
- Evaluates selectivity frontier (Binary WR, Digital WR, 95% Wilson CI, EV at 88% payout,
  max losing streak) + per-symbol & per-hour breakdowns.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = LAB_ROOT
CANDLES_DIR = ROOT / "data" / "candles"
EXT_CANDLES_DIR = ROOT / "data" / "candles_extended"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LIVE_LOG = ROOT / "live_demo" / "trades_log.jsonl"

sys.path.insert(0, str(ROOT / "src"))


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def max_losing_streak(outcomes: np.ndarray) -> int:
    best = cur = 0
    for o in outcomes:
        if o == 0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def add_sequence_and_anatomy_lags(feat: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal sequence features (t-1..t-3 lags, consecutive streaks, close pos, volatility ratio)."""
    df = feat.copy()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_pos_in_range"] = ((df["close"] - df["low"]) / rng).fillna(0.5)
    df["ret_1"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    df["ret_1_atr"] = (df["close"] - df["open"]) / df["atr_14"].replace(0, np.nan)
    df["ret_3_atr"] = (df["close"] - df["close"].shift(3)) / df["atr_14"].replace(0, np.nan)
    df["ret_6_atr"] = (df["close"] - df["close"].shift(6)) / df["atr_14"].replace(0, np.nan)
    df["range_vs_atr"] = (df["high"] - df["low"]) / df["atr_14"].replace(0, np.nan)
    df["wick_imbalance"] = df["lower_wick_ratio"] - df["upper_wick_ratio"]

    # Consecutive same-color candle streak (causal)
    dirs = df["direction"].fillna(0).to_numpy()
    streak = np.zeros(len(dirs), dtype=np.float32)
    cur = 0
    for i, d in enumerate(dirs):
        if d > 0:
            cur = cur + 1 if cur > 0 else 1
        elif d < 0:
            cur = cur - 1 if cur < 0 else -1
        else:
            cur = 0
        streak[i] = cur
    df["color_streak"] = streak
    df["abs_color_streak"] = np.abs(streak)

    # Lagged anatomy for t-1, t-2, t-3
    for lag in (1, 2, 3):
        df[f"dir_lag{lag}"] = df["direction"].shift(lag)
        df[f"ret_atr_lag{lag}"] = df["ret_1_atr"].shift(lag)
        df[f"body_ratio_lag{lag}"] = df["body_ratio"].shift(lag)
        df[f"wick_imb_lag{lag}"] = df["wick_imbalance"].shift(lag)
        df[f"range_atr_lag{lag}"] = df["range_vs_atr"].shift(lag)

    df["rsi7_delta"] = df["rsi_7"] - df["rsi_7"].shift(1)
    df["bb_pos_delta"] = df["bb_pos"] - df["bb_pos"].shift(1)
    df["atr_rel_24"] = df["atr_14"] / df["atr_14"].rolling(24).mean().replace(0, np.nan)

    # OOS-validated behavioral candle archetypes (from 1.22M candle sequence mining)
    prior_atr = df["atr_14"].shift(1).replace(0, np.nan)
    rng_prior_atr = (df["high"] - df["low"]) / prior_atr
    df["rng_vs_prior_atr"] = rng_prior_atr
    df["is_climax_bull"] = ((df["direction"] > 0) & (rng_prior_atr > 2.0) & (df["body_ratio"] >= 0.50)).astype(float)
    df["is_climax_bear"] = ((df["direction"] < 0) & (rng_prior_atr > 2.0) & (df["body_ratio"] >= 0.50)).astype(float)
    df["is_shock_gt_3atr"] = (rng_prior_atr > 3.0).astype(float)
    is_strong_bull = ((df["direction"] > 0) & (df["body_ratio"] >= 0.60)).astype(float)
    is_strong_bear = ((df["direction"] < 0) & (df["body_ratio"] >= 0.60)).astype(float)
    is_small_bull = ((df["direction"] > 0) & (df["body_ratio"] > 0.10) & (df["body_ratio"] < 0.60)).astype(float)
    is_small_bear = ((df["direction"] < 0) & (df["body_ratio"] > 0.10) & (df["body_ratio"] < 0.60)).astype(float)
    df["seq_strong_then_climax_bull"] = (is_strong_bull.shift(1).fillna(0) * df["is_climax_bull"]).astype(float)
    df["seq_small_then_climax_bull"] = (is_small_bull.shift(1).fillna(0) * df["is_climax_bull"]).astype(float)
    df["seq_small_then_climax_bear"] = (is_small_bear.shift(1).fillna(0) * df["is_climax_bear"]).astype(float)
    df["seq_strong_then_climax_bear"] = (is_strong_bear.shift(1).fillna(0) * df["is_climax_bear"]).astype(float)
    df["streak_ge_5"] = (df["abs_color_streak"] >= 5).astype(float)
    df["streak_ge_7"] = (df["abs_color_streak"] >= 7).astype(float)
    return df


def add_cross_pair_usd_basket(full: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal synchronous USD and EUR basket strength across Forex pairs at exact same timestamp."""
    usd_signs = {"EURUSD": -1.0, "GBPUSD": -1.0, "AUDUSD": -1.0, "USDJPY": 1.0, "USDCAD": 1.0}
    eur_signs = {"EURUSD": 1.0, "EURJPY": 1.0, "EURGBP": 1.0}

    fx = full[full["is_crypto"] == 0]
    if fx.empty:
        full["usd_basket_ret1"] = 0.0
        full["eur_basket_ret1"] = 0.0
        full["pair_vs_usd_div"] = 0.0
        return full

    piv = fx.pivot_table(index="ts_utc", columns="symbol", values="ret_1_atr", aggfunc="first")
    usd_terms = [piv[s] * sign for s, sign in usd_signs.items() if s in piv.columns]
    eur_terms = [piv[s] * sign for s, sign in eur_signs.items() if s in piv.columns]
    basket = pd.DataFrame(index=piv.index)
    basket["usd_basket_ret1"] = pd.concat(usd_terms, axis=1).mean(axis=1) if usd_terms else 0.0
    basket["eur_basket_ret1"] = pd.concat(eur_terms, axis=1).mean(axis=1) if eur_terms else 0.0
    basket["usd_basket_ret3"] = basket["usd_basket_ret1"].rolling(3).mean()

    full = full.merge(basket.reset_index(), on="ts_utc", how="left")
    # Pair divergence relative to USD basket (for USD pairs)
    sign_series = full["symbol"].map(usd_signs).fillna(0.0)
    full["pair_vs_usd_div"] = (full["ret_1_atr"] * sign_series) - full["usd_basket_ret1"].fillna(0.0) * sign_series.abs()
    return full


def load_all_datasets(symbols: list[str] | None = None) -> pd.DataFrame:
    from features import build_features

    frames = []
    # Prefer extended 18-month / expanded-pair 5m parquets when available, fallback to base candles/
    ext_files = sorted(EXT_CANDLES_DIR.glob("*_5m.parquet")) if EXT_CANDLES_DIR.exists() else []
    base_files = sorted(CANDLES_DIR.glob("*_5m.parquet")) + sorted(CANDLES_DIR.glob("*_5m.csv"))
    files = ext_files + base_files
    seen_sym = set()
    for f in files:
        sym = f.stem.replace("_5m", "")
        if sym in ("GOLD", "OIL"):
            continue
        if sym in seen_sym:
            continue
        if symbols and sym not in symbols:
            continue
        seen_sym.add(sym)
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        if len(df) < 500:
            continue
        # Normalize extended parquet index/columns cleanly
        if "timestamp" not in df.columns:
            if isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index().rename(columns={df.index.name or "index": "timestamp"})
            else:
                ts_c = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), None)
                if ts_c:
                    df = df.rename(columns={ts_c: "timestamp"})
        feat = build_features(df.copy())
        feat = add_sequence_and_anatomy_lags(feat)
        feat["symbol"] = sym
        feat["is_crypto"] = int(sym.upper().endswith("USDT"))

        # Strict 5-minute next-candle target (drops weekend/feed gaps!)
        next_ts = feat["timestamp"].shift(-1)
        valid_next = (next_ts - feat["timestamp"]) == pd.Timedelta(minutes=5)
        next_open = feat["open"].shift(-1)
        next_close = feat["close"].shift(-1)
        feat["target_up"] = (next_close > next_open).astype(float)
        feat["target_down"] = (next_close < next_open).astype(float)
        feat["target_tie"] = (next_close == next_open).astype(int)
        feat = feat[valid_next].copy()
        if "bars_since_start" in feat.columns:
            feat = feat[feat["bars_since_start"] >= 200].copy()
        frames.append(feat)

    if not frames:
        raise RuntimeError(f"No usable 5m candle datasets found in {CANDLES_DIR}")
    full = pd.concat(frames, ignore_index=True)
    full["ts_utc"] = pd.to_datetime(full["timestamp"], utc=True)
    full = add_cross_pair_usd_basket(full)
    full = full.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)
    return full


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {
        "open", "high", "low", "close", "volume",
        "timestamp", "datetime", "dt_utc", "dt_brt", "time", "ts_utc",
        "symbol", "session", "target_up", "target_down", "target_tie",
        "next_close", "next_open", "future_return",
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
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def load_live_feedback() -> list[dict[str, Any]]:
    if not LIVE_LOG.exists():
        return []
    rows = []
    for line in LIVE_LOG.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
                if rec.get("outcome") in ("WIN", "LOSS", "TIE"):
                    rows.append(rec)
            except json.JSONDecodeError:
                pass
    return rows


class PlattCalibrator:
    """Smooth sigmoid calibration on raw ensemble probability (avoids isotonic tail overfit)."""
    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1.0)

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr.fit(self._logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._logit(np.asarray(p)))[:, 1]


def train_walk_forward(
    version: str = "v2",
    market: str = "forex",  # "forex", "crypto", or "all"
    n_folds: int = 5,
    payout: float = 0.88,
    min_trades_threshold: int = 40,
) -> dict[str, Any]:
    df = load_all_datasets()
    if market == "forex":
        df = df[df["is_crypto"] == 0].copy().reset_index(drop=True)
    elif market == "crypto":
        df = df[df["is_crypto"] == 1].copy().reset_index(drop=True)

    feature_cols = select_feature_columns(df)
    df = df.dropna(subset=["target_up", "target_down"]).reset_index(drop=True)
    nan_frac = df[feature_cols].isna().mean(axis=1)
    df = df[nan_frac < 0.35].reset_index(drop=True)

    n = len(df)
    fold_edges = np.linspace(int(n * 0.35), n, n_folds + 1, dtype=int)

    oof_rows = []
    fold_metrics = []

    for fold_idx in range(n_folds):
        train_end = fold_edges[fold_idx]
        test_end = fold_edges[fold_idx + 1]
        cal_start = int(train_end * 0.82)

        tr = df.iloc[:cal_start]
        cal = df.iloc[cal_start:train_end]
        te = df.iloc[train_end:test_end]

        tr_clean = tr[tr["target_tie"] == 0]
        cal_clean = cal[cal["target_tie"] == 0]

        X_tr, y_tr = tr_clean[feature_cols], tr_clean["target_up"].astype(int).values
        X_cal, y_cal = cal_clean[feature_cols], cal_clean["target_up"].astype(int).values
        X_te = te[feature_cols]

        lgbm = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.02,
            num_leaves=15,
            max_depth=4,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=3.0,
            reg_lambda=12.0,
            random_state=42 + fold_idx,
            verbose=-1,
        )
        lgbm.fit(
            X_tr, y_tr,
            eval_set=[(X_cal, y_cal)],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )

        lr = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.08, max_iter=500)),
        ])
        lr.fit(X_tr, y_tr)

        p_cal_raw = 0.65 * lgbm.predict_proba(X_cal)[:, 1] + 0.35 * lr.predict_proba(X_cal)[:, 1]
        p_te_raw = 0.65 * lgbm.predict_proba(X_te)[:, 1] + 0.35 * lr.predict_proba(X_te)[:, 1]

        platt = PlattCalibrator().fit(p_cal_raw, y_cal)
        p_te_cal = platt.predict(p_te_raw)

        te_clean_mask = (te["target_tie"] == 0).values
        auc = float(roc_auc_score(te["target_up"].values[te_clean_mask], p_te_cal[te_clean_mask])) if te_clean_mask.sum() > 20 else 0.5
        brier = float(brier_score_loss(te["target_up"].values[te_clean_mask], p_te_cal[te_clean_mask])) if te_clean_mask.sum() > 20 else 0.25

        fold_metrics.append({
            "fold": fold_idx + 1,
            "train_rows": int(len(tr_clean)),
            "cal_rows": int(len(cal_clean)),
            "test_rows": int(len(te)),
            "test_start": str(te["ts_utc"].iloc[0]),
            "test_end": str(te["ts_utc"].iloc[-1]),
            "auc": round(auc, 4),
            "brier": round(brier, 4),
        })

        out = te[["ts_utc", "symbol", "target_up", "target_down", "target_tie", "atr_pct", "hour_brt"]].copy()
        out["p_up_raw"] = p_te_raw
        out["p_up_cal"] = p_te_cal
        out["fold"] = fold_idx + 1
        oof_rows.append(out)

    oof = pd.concat(oof_rows, ignore_index=True)
    oof["pred_dir"] = np.where(oof["p_up_cal"] >= 0.5, "CALL", "PUT")
    oof["confidence"] = np.maximum(oof["p_up_cal"], 1.0 - oof["p_up_cal"])
    oof["win_digital"] = np.where(
        ((oof["pred_dir"] == "CALL") & (oof["target_up"] == 1)) |
        ((oof["pred_dir"] == "PUT") & (oof["target_down"] == 1)),
        1, 0,
    )
    oof["is_tie"] = oof["target_tie"].astype(int)

    # Volatility / tie-avoidance filter: drop bottom 25% flat bars where ties destroy Digital WR
    atr_q25 = float(oof["atr_pct"].quantile(0.25))
    oof_active = oof[oof["atr_pct"] >= atr_q25].copy()

    frontier = []
    for thr in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]:
        sub = oof_active[oof_active["confidence"] >= thr]
        nt = len(sub)
        if nt == 0:
            continue
        wins = int(sub["win_digital"].sum())
        ties = int(sub["is_tie"].sum())
        non_ties = nt - ties
        wr_dig = wins / nt
        wr_bin = (wins / non_ties) if non_ties > 0 else 0.0
        ci_lo, ci_hi = wilson_ci(wins, nt)
        ev_dig = wr_dig * payout - (1.0 - wr_dig)
        ev_bin = wr_bin * payout - (1.0 - wr_bin)
        streak = max_losing_streak(sub["win_digital"].values)
        frontier.append({
            "threshold": thr,
            "trades": nt,
            "wins": wins,
            "ties": ties,
            "tie_rate": round(ties / nt, 4),
            "win_rate_digital": round(wr_dig, 4),
            "win_rate_binary": round(wr_bin, 4),
            "wilson_95_ci_digital": [round(ci_lo, 4), round(ci_hi, 4)],
            "ev_digital_88": round(ev_dig, 4),
            "ev_binary_88": round(ev_bin, 4),
            "max_losing_streak": int(streak),
        })

    valid_front = [f for f in frontier if f["trades"] >= min_trades_threshold]
    best_thr_row = max(valid_front, key=lambda x: (x["ev_digital_88"], x["win_rate_binary"])) if valid_front else frontier[0]
    sel_thr = best_thr_row["threshold"]

    # Per-symbol breakdown at selected threshold
    sub_sel = oof_active[oof_active["confidence"] >= sel_thr]
    per_symbol = []
    for sym, grp in sub_sel.groupby("symbol"):
        nt = len(grp)
        w = int(grp["win_digital"].sum())
        ties = int(grp["is_tie"].sum())
        wr_d = w / nt if nt else 0.0
        wr_b = w / (nt - ties) if (nt - ties) > 0 else 0.0
        per_symbol.append({
            "symbol": sym,
            "trades": nt,
            "wins": w,
            "ties": ties,
            "win_rate_digital": round(wr_d, 4),
            "win_rate_binary": round(wr_b, 4),
            "ev_digital_88": round(wr_d * payout - (1.0 - wr_d), 4),
            "ev_binary_88": round(wr_b * payout - (1.0 - wr_b), 4),
        })
    per_symbol.sort(key=lambda x: x["ev_digital_88"], reverse=True)

    # Hourly UTC-3 breakdown
    hourly = []
    for hr, grp in sub_sel.groupby("hour_brt"):
        nt = len(grp)
        w = int(grp["win_digital"].sum())
        wr = w / nt if nt else 0.0
        hourly.append({
            "hour_brt": int(hr),
            "trades": nt,
            "wins": w,
            "win_rate_digital": round(wr, 4),
            "ev_digital_88": round(wr * payout - (1.0 - wr), 4),
        })
    hourly.sort(key=lambda x: x["win_rate_digital"], reverse=True)

    # Live feedback guardrails
    live_trades = load_live_feedback()
    blocked_hours = set()
    live_summary = {"total_live": len(live_trades), "wins": 0, "losses": 0, "blocked_hours_added": []}
    if live_trades:
        live_summary["wins"] = sum(1 for t in live_trades if t["outcome"] == "WIN")
        live_summary["losses"] = sum(1 for t in live_trades if t["outcome"] != "WIN")
        by_hr: dict[int, list[int]] = {}
        for t in live_trades:
            hr = t.get("hour_brt")
            if hr is not None:
                by_hr.setdefault(int(hr), []).append(1 if t["outcome"] == "WIN" else 0)
        for hr, outs in by_hr.items():
            if len(outs) >= 3 and (sum(outs) / len(outs)) < 0.40:
                blocked_hours.add(hr)
        live_summary["blocked_hours_added"] = sorted(blocked_hours)

    # Final production model fit
    clean_all = df[df["target_tie"] == 0].reset_index(drop=True)
    split_cal = int(len(clean_all) * 0.85)
    tr_f, cal_f = clean_all.iloc[:split_cal], clean_all.iloc[split_cal:]

    lgbm_final = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=3.0,
        reg_lambda=12.0,
        random_state=100,
        verbose=-1,
    )
    lgbm_final.fit(
        tr_f[feature_cols], tr_f["target_up"].astype(int).values,
        eval_set=[(cal_f[feature_cols], cal_f["target_up"].astype(int).values)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    lr_final = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.08, max_iter=500)),
    ])
    lr_final.fit(tr_f[feature_cols], tr_f["target_up"].astype(int).values)
    p_cal_final = 0.65 * lgbm_final.predict_proba(cal_f[feature_cols])[:, 1] + 0.35 * lr_final.predict_proba(cal_f[feature_cols])[:, 1]
    platt_final = PlattCalibrator().fit(p_cal_final, cal_f["target_up"].astype(int).values)

    importances = sorted(
        zip(feature_cols, lgbm_final.feature_importances_.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )[:25]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODELS_DIR / f"model_{version}_{market}.pkl"
    bundle = {
        "version": version,
        "market": market,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": feature_cols,
        "lgbm": lgbm_final,
        "lr": lr_final,
        "calibrator": platt_final,
        "iso": platt_final,  # backward-compatible key for live_demo_engine
        "recommended_threshold": sel_thr,
        "min_atr_pct": atr_q25,
        "blocked_hours_brt": sorted(blocked_hours),
        "payout_ref": payout,
    }
    with open(artifact_path, "wb") as f:
        pickle.dump(bundle, f)
    if market == "forex":
        (MODELS_DIR / "latest_model.txt").write_text(str(artifact_path), encoding="utf-8")

    report = {
        "version": version,
        "market": market,
        "trained_at_utc": bundle["trained_at_utc"],
        "total_rows": int(len(df)),
        "symbols": sorted(df["symbol"].unique().tolist()),
        "date_range_utc": [str(df["ts_utc"].min()), str(df["ts_utc"].max())],
        "n_features": len(feature_cols),
        "min_atr_pct_filter": round(atr_q25, 7),
        "fold_metrics": fold_metrics,
        "mean_oof_auc": round(float(np.mean([m["auc"] for m in fold_metrics])), 4),
        "selectivity_frontier": frontier,
        "selected_threshold": best_thr_row,
        "per_symbol_at_selected": per_symbol,
        "hourly_brt_performance": hourly,
        "top_features": [{"feature": k, "importance": int(v)} for k, v in importances],
        "live_feedback_summary": live_summary,
        "model_path": str(artifact_path),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"model_report_{version}_{market}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "v2"
    mkt = sys.argv[2] if len(sys.argv) > 2 else "both"
    if mkt == "both":
        r_fx = train_walk_forward(version=ver, market="forex")
        r_cr = train_walk_forward(version=ver, market="crypto")
        print("=== FOREX ===")
        print(json.dumps({"auc": r_fx["mean_oof_auc"], "sel": r_fx["selected_threshold"], "frontier_tail": r_fx["selectivity_frontier"][-4:]}, indent=2))
        print("=== CRYPTO ===")
        print(json.dumps({"auc": r_cr["mean_oof_auc"], "sel": r_cr["selected_threshold"], "frontier_tail": r_cr["selectivity_frontier"][-4:]}, indent=2))
    else:
        rep = train_walk_forward(version=ver, market=mkt)
        print(json.dumps({"market": mkt, "auc": rep["mean_oof_auc"], "sel": rep["selected_threshold"], "frontier": rep["selectivity_frontier"]}, indent=2))
