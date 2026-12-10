"""Modelo v5 "Doctrine": gatilhos de price-action dos videos/docs + meta-modelo calibrado.

Arquitetura:
  Estagio 1 (doutrina, `doctrine.py`): so existe candidato quando ha sinal claro de vela/price-action
  em contexto (climax, pin em extremo, engolfo com tendencia ou na banda, exaustao+RSI, pullback BB).
  Estagio 2 (v5): LightGBM + Logistic calibrados (Platt) estimam P(gatilho vence a proxima vela M5),
  usando as 127-137 features causais do v4 (macro 5m VIX/WTI/DXY, order flow, basis, BTC leader)
  + features da doutrina com sinal orientado pela direcao do gatilho.

Validacao honesta (zero look-ahead):
  - Mesmos folds walk-forward do v4 (inicio em 35% da serie, 5 folds cronologicos).
  - Limiar escolhido SO nas janelas de calibracao (nunca no teste) e aplicado ao teste.
  - Digital: empate conta como derrota. Breakeven payout 88% = 53,19%.
  - Teste de causalidade: truncar a serie no instante t nao altera os sinais ate t.

Uso: python train_model_v5_doctrine.py [forex_macro|crypto_rich|all]
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from doctrine import TRIGGERS, doctrine_signals  # noqa: E402
from train_model import PlattCalibrator  # noqa: E402
from train_model_v4_alpha import build_rich_dataset, select_clean_features  # noqa: E402

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
PAYOUT = 0.88
BREAKEVEN = 1.0 / (1.0 + PAYOUT)

V4_REFERENCE = {
    "forex_macro": {"thr": 0.56, "trades": 496, "wr_digital": 0.5726, "wr_binary": 0.6030,
                    "note": "ponto isolado do frontier OOF (0.54 -> 53.16%, 0.58 -> 47.14%)"},
    "crypto_rich": {"thr": 0.56, "trades": 5844, "wr_digital": 0.5619, "wr_binary": 0.5695,
                    "note": "frontier estavel 0.54-0.58"},
}


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    adj = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - adj) / den, (centre + adj) / den)


def max_losing_streak(wins: np.ndarray) -> int:
    best = cur = 0
    for w in wins:
        cur = 0 if w else cur + 1
        best = max(best, cur)
    return best


def add_doctrine(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sym, g in df.groupby("symbol", sort=False):
        g = g.sort_values("ts_utc").copy()
        sig = doctrine_signals(g)
        for col in sig.columns:
            g[col] = sig[col].values
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["ts_utc", "symbol"]).reset_index(drop=True)


SIGNED_COLS = ("ret_1_atr", "dist_ema_21_atr", "dist_ema_50_atr", "macd_hist", "bb_pos", "rsi_14", "rsi_7",
               "m15_trend", "h1_trend", "m5_dxy_ret6", "m5_vix_ret6", "m5_wti_ret6", "basis_z24",
               "taker_delta", "cvd_6", "btc_ret_1_atr", "btc_ret_3_atr", "color_streak", "usd_basket_ret1")


def doctrine_feature_frame(ev: pd.DataFrame, base_cols: list[str]) -> pd.DataFrame:
    X = ev[base_cols].replace([np.inf, -np.inf], np.nan).copy()
    d = ev["doc_dir"].astype(float)
    X["doc_dir"] = d
    X["doc_n"] = ev["doc_n"].astype(float)
    X["doc_rng_mult"] = ev["doc_rng_mult"].astype(float)
    X["doc_streak_signed"] = ev["doc_streak"].astype(float) * d
    X["doc_mtf_align"] = ev["doc_mtf_align"].astype(float)
    for t in TRIGGERS:
        X[f"tag_{t}"] = (ev["doc_tag"] == t).astype(float)
    for c in SIGNED_COLS:
        if c in ev.columns:
            v = ev[c].astype(float)
            if c in ("rsi_14", "rsi_7"):
                v = v - 50.0
            elif c == "bb_pos":
                v = v - 0.5
            elif c in ("m15_trend", "h1_trend"):
                v = v * 2.0 - 1.0
            X[f"sgn_{c}"] = v * d
    return X


def fit_stage2(X_tr: pd.DataFrame, y_tr: np.ndarray, X_cal: pd.DataFrame, y_cal: np.ndarray, seed: int):
    lgbm = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.02, num_leaves=7, max_depth=3,
        min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_alpha=4.0, reg_lambda=15.0, random_state=seed, verbose=-1,
    )
    lgbm.fit(X_tr, y_tr, eval_set=[(X_cal, y_cal)], callbacks=[lgb.early_stopping(40, verbose=False)])
    lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                   ("clf", LogisticRegression(C=0.03, max_iter=800))])
    lr.fit(X_tr, y_tr)
    raw_cal = 0.65 * lgbm.predict_proba(X_cal)[:, 1] + 0.35 * lr.predict_proba(X_cal)[:, 1]
    platt = PlattCalibrator().fit(raw_cal, y_cal)
    return lgbm, lr, platt


def predict_stage2(models, X: pd.DataFrame) -> np.ndarray:
    lgbm, lr, platt = models
    raw = 0.65 * lgbm.predict_proba(X)[:, 1] + 0.35 * lr.predict_proba(X)[:, 1]
    return platt.predict(raw)


def summarize(win: np.ndarray, tie: np.ndarray) -> dict[str, Any]:
    n = int(len(win))
    w = int(win.sum())
    t = int(tie.sum())
    wr_d = w / n if n else 0.0
    wr_b = w / (n - t) if (n - t) > 0 else 0.0
    lo, hi = wilson(w, n)
    return {"trades": n, "wins": w, "ties": t, "wr_digital": round(wr_d, 4), "wr_binary": round(wr_b, 4),
            "wilson95_digital": [round(lo, 4), round(hi, 4)],
            "ev_digital_88": round(wr_d * PAYOUT - (1 - wr_d), 4),
            "ev_binary_88": round(wr_b * PAYOUT - (1 - wr_b), 4),
            "max_losing_streak": max_losing_streak(win) if n else 0}


def train_v5(mode: str, n_folds: int = 5) -> dict[str, Any]:
    t0 = time.time()
    df = build_rich_dataset(mode)
    df = df.dropna(subset=["target_up", "target_down"]).reset_index(drop=True)
    base_cols = select_clean_features(df)
    df = add_doctrine(df)
    n = len(df)
    print(f"[v5:{mode}] rows={n} base_feats={len(base_cols)} build={time.time() - t0:.0f}s", flush=True)

    df["doc_win"] = np.where(df["doc_dir"] == 1, df["target_up"], np.where(df["doc_dir"] == -1, df["target_down"], np.nan))
    is_ev = df["doc_dir"] != 0
    fold_edges = np.linspace(int(n * 0.35), n, n_folds + 1, dtype=int)

    thr_grid = [0.50, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.60, 0.62]
    oof = []
    chosen_thr = []
    for fi in range(n_folds):
        tr_end, te_end = fold_edges[fi], fold_edges[fi + 1]
        cal_start = int(tr_end * 0.80)
        tr = df.iloc[:cal_start]
        cal = df.iloc[cal_start:tr_end]
        te = df.iloc[tr_end:te_end]
        tr_e, cal_e, te_e = tr[tr["doc_dir"] != 0], cal[cal["doc_dir"] != 0], te[te["doc_dir"] != 0]
        cols = [c for c in base_cols if tr_e[c].nunique(dropna=True) >= 2]
        X_tr, X_cal, X_te = (doctrine_feature_frame(x, cols) for x in (tr_e, cal_e, te_e))
        y_tr, y_cal = tr_e["doc_win"].astype(int).values, cal_e["doc_win"].astype(int).values
        models = fit_stage2(X_tr, y_tr, X_cal, y_cal, seed=500 + fi)
        p_cal = predict_stage2(models, X_cal)
        p_te = predict_stage2(models, X_te)

        # Limiar escolhido NA CALIBRACAO: maior WR digital com >= 60 trades e Wilson-low > breakeven,
        # senao o de maior WR com >= 60 trades.
        cal_tie = (cal_e["target_tie"] == 1).values
        best = None
        for thr in thr_grid:
            m = p_cal >= thr
            if m.sum() < 60:
                continue
            s = summarize(y_cal[m], cal_tie[m])
            key = (s["wilson95_digital"][0] > BREAKEVEN, s["wr_digital"])
            if best is None or key > best[0]:
                best = (key, thr)
        thr_sel = best[1] if best else 0.56
        chosen_thr.append(thr_sel)

        out = te_e[["ts_utc", "symbol", "doc_dir", "doc_tag", "doc_win", "target_tie", "hour_brt", "atr_pct"]].copy()
        out["p_win"] = p_te
        out["fold"] = fi + 1
        out["thr_sel"] = thr_sel
        oof.append(out)
        print(f"[v5:{mode}] fold {fi + 1}: train_ev={len(tr_e)} cal_ev={len(cal_e)} test_ev={len(te_e)} thr_sel={thr_sel}", flush=True)

    oof = pd.concat(oof, ignore_index=True)
    win = oof["doc_win"].astype(int).values
    tie = oof["target_tie"].astype(int).values

    # (A) Doutrina pura (sem modelo), por gatilho
    by_tag = {t: summarize(win[oof["doc_tag"].values == t], tie[oof["doc_tag"].values == t]) for t in TRIGGERS}
    doctrine_raw = summarize(win, tie)
    # (B) v5 com limiar pre-escolhido em cada fold (estimativa honesta)
    sel = oof["p_win"].values >= oof["thr_sel"].values
    v5_honest = summarize(win[sel], tie[sel])
    v5_honest_by_tag = {t: summarize(win[sel & (oof["doc_tag"].values == t)], tie[sel & (oof["doc_tag"].values == t)]) for t in TRIGGERS}
    # (C) Frontier de referencia (ex-post, nao usar para escolher)
    frontier = []
    for thr in thr_grid:
        m = oof["p_win"].values >= thr
        if m.sum() >= 20:
            frontier.append({"threshold": thr, **summarize(win[m], tie[m])})
    # Sessao forex (05-17 BRT) para o v5 honesto
    sess = (oof["hour_brt"].values >= 5) & (oof["hour_brt"].values < 17)
    v5_honest_session = summarize(win[sel & sess], tie[sel & sess])

    # Treino final: tudo ate 85% treina, 15% calibra; limiar = mediana dos escolhidos nos folds
    ev_all = df[is_ev].reset_index(drop=True)
    sp = int(len(ev_all) * 0.85)
    cols = [c for c in base_cols if ev_all.iloc[:sp][c].nunique(dropna=True) >= 2]
    X_tr_f, X_cal_f = doctrine_feature_frame(ev_all.iloc[:sp], cols), doctrine_feature_frame(ev_all.iloc[sp:], cols)
    models_f = fit_stage2(X_tr_f, ev_all.iloc[:sp]["doc_win"].astype(int).values,
                          X_cal_f, ev_all.iloc[sp:]["doc_win"].astype(int).values, seed=999)
    thr_final = float(np.median(chosen_thr))

    ref = V4_REFERENCE[mode]
    promote = (v5_honest["trades"] >= 150 and v5_honest["wr_digital"] >= ref["wr_digital"]
               and v5_honest["wilson95_digital"][0] > BREAKEVEN)

    bundle = {"version": "v5_doctrine", "mode": mode, "base_cols": cols, "lgbm": models_f[0], "lr": models_f[1],
              "calibrator": models_f[2], "threshold": thr_final, "promoted": bool(promote),
              "feature_columns": list(X_tr_f.columns)}
    model_path = MODELS_DIR / f"model_v5_doctrine_{mode}.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(bundle, fh)

    imp = pd.Series(models_f[0].feature_importances_, index=X_tr_f.columns).sort_values(ascending=False)
    report = {
        "version": "v5_doctrine", "mode": mode, "rows": int(n), "events_total": int(is_ev.sum()),
        "event_rate": round(float(is_ev.mean()), 4), "symbols": sorted(df["symbol"].unique().tolist()),
        "breakeven_88": round(BREAKEVEN, 4),
        "doctrine_raw_oos": doctrine_raw, "doctrine_raw_oos_by_tag": by_tag,
        "v5_honest_oos": v5_honest, "v5_honest_oos_by_tag": v5_honest_by_tag,
        "v5_honest_oos_session_05_17": v5_honest_session,
        "thresholds_selected_on_cal": chosen_thr, "threshold_final": thr_final,
        "v5_frontier_ex_post_reference_only": frontier,
        "v4_reference": ref, "promoted_over_v4": bool(promote),
        "top_features": [[k, int(v)] for k, v in imp.head(20).items()],
        "model_path": str(model_path), "elapsed_s": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / f"model_report_v5_doctrine_{mode}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    oof.to_parquet(REPORTS_DIR / f"v5_doctrine_oof_{mode}.parquet")
    print(json.dumps({k: report[k] for k in ("doctrine_raw_oos", "v5_honest_oos", "v5_honest_oos_session_05_17",
                                             "thresholds_selected_on_cal", "promoted_over_v4")}, indent=1), flush=True)
    return report


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    modes = ["forex_macro", "crypto_rich"] if arg == "all" else [arg]
    for m in modes:
        train_v5(m)
