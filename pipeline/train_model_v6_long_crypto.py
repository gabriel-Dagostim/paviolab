"""v6 Long Crypto: meta-modelo sobre gatilhos da doutrina com 2019-2026 (8 moedas, order flow taker).

Validacao walk-forward ANUAL: para cada ano Y (2021..2026) treina com anos < Y (ultimos 15% como calibracao),
testa em Y. Limiar escolhido so na calibracao. Digital: empate = derrota. Breakeven 86% = 53,76%.
Features = as mesmas que o scorer ao vivo produz para cripto (build_features + sequencia + vol/sessao +
taker order flow + BTC leader) + features da doutrina. Sem perp/funding/OI/macro (nao existem em 7 anos).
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

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from doctrine import TRIGGERS, doctrine_signals  # noqa: E402
from features import build_features  # noqa: E402
from train_model import add_sequence_and_anatomy_lags  # noqa: E402
from train_model_v4_alpha import add_institutional_and_vol_features, select_clean_features  # noqa: E402
from train_model_v5_doctrine import doctrine_feature_frame, fit_stage2, predict_stage2, summarize  # noqa: E402

HIST = ROOT / "data" / "history_max"
CACHE = ROOT / "data" / "history_max" / "v6_events"
CACHE.mkdir(parents=True, exist_ok=True)
SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
BE86 = 1 / 1.86


def taker_features(feat: pd.DataFrame) -> pd.DataFrame:
    """Identico ao bloco inline de v4_live_scorer (cripto)."""
    vol = feat["volume"].replace(0, np.nan)
    tbr = (feat["taker_buy_base"] / vol).clip(0.0, 1.0).fillna(0.5)
    td = 2.0 * tbr - 1.0
    feat["taker_buy_ratio"] = tbr
    feat["taker_delta"] = td
    feat["taker_delta_lag1"] = td.shift(1)
    feat["taker_delta_lag2"] = td.shift(2)
    feat["cvd_3"], feat["cvd_6"], feat["cvd_12"] = td.rolling(3).sum(), td.rolling(6).sum(), td.rolling(12).sum()
    feat["of_price_divergence"] = feat["ret_1_atr"].fillna(0.0) * (-td)
    feat["absorption_bear_trap"] = ((feat["direction"] > 0) & (tbr < 0.46) & (feat["range_vs_atr"] > 1.2)).astype(float)
    feat["absorption_bull_trap"] = ((feat["direction"] < 0) & (tbr > 0.54) & (feat["range_vs_atr"] > 1.2)).astype(float)
    nt, qv = feat["num_trades"].astype(float), feat["quote_volume"].astype(float)
    avg_sz = qv / nt.replace(0, np.nan)
    feat["num_trades_z24"] = (nt - nt.rolling(24).mean()) / nt.rolling(24).std().replace(0, np.nan)
    feat["quote_vol_z24"] = (qv - qv.rolling(24).mean()) / qv.rolling(24).std().replace(0, np.nan)
    feat["avg_trade_size_z24"] = (avg_sz - avg_sz.rolling(24).mean()) / avg_sz.rolling(24).std().replace(0, np.nan)
    return feat


def build_symbol(sym: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev_p, btc_p = CACHE / f"{sym}_events.parquet", CACHE / f"{sym}_leader.parquet"
    if ev_p.exists():
        return pd.read_parquet(ev_p), (pd.read_parquet(btc_p) if btc_p.exists() else None)
    raw = pd.read_parquet(HIST / f"{sym}_5m.parquet").sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    evs, leads = [], []
    for y in sorted(raw["timestamp"].dt.year.unique()):
        idx = np.where((raw["timestamp"].dt.year == y).values)[0]
        if len(idx) < 2000:
            continue
        blk = raw.iloc[max(0, idx[0] - 600): idx[-1] + 2].reset_index(drop=True)
        f = build_features(blk.copy()).reset_index(drop=True)
        f = f.merge(blk[["timestamp", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"]], on="timestamp", how="left")
        f = add_sequence_and_anatomy_lags(f)
        f = add_institutional_and_vol_features(f)
        f = taker_features(f)
        sig = doctrine_signals(f)
        for c in sig.columns:
            f[c] = sig[c].values
        nxt_o, nxt_c = f["open"].shift(-1), f["close"].shift(-1)
        valid = ((f["timestamp"].shift(-1) - f["timestamp"]) == pd.Timedelta(minutes=5)) & (f["timestamp"].dt.year == y) & (f["bars_since_start"] >= 300)
        f["target_up"] = (nxt_c > nxt_o).astype(float)
        f["target_down"] = (nxt_c < nxt_o).astype(float)
        f["target_tie"] = (nxt_c == nxt_o).astype(int)
        if sym == "BTCUSDT":
            leads.append(f.loc[(f["timestamp"].dt.year == y), ["timestamp", "ret_1_atr", "ret_3_atr", "taker_delta", "is_climax_bull", "is_climax_bear"]])
        e = f[valid & (f["doc_dir"] != 0)].copy()
        num = e.select_dtypes(include=[np.number, bool]).columns
        e[num] = e[num].astype("float32")
        evs.append(e)
        print(f"  {sym} {y}: {len(e)} gatilhos", flush=True)
    ev = pd.concat(evs, ignore_index=True)
    ev["symbol"] = sym
    ev.to_parquet(ev_p, index=False)
    lead = None
    if leads:
        lead = pd.concat(leads, ignore_index=True)
        lead.to_parquet(btc_p, index=False)
    return ev, lead


def main() -> None:
    t0 = time.time()
    parts, lead = [], None
    for s in SYMS:
        if not (HIST / f"{s}_5m.parquet").exists():
            print(f"[v6] sem dados {s}", flush=True)
            continue
        e, l_ = build_symbol(s)
        parts.append(e)
        if l_ is not None:
            lead = l_
    df = pd.concat(parts, ignore_index=True)
    df["ts_utc"] = pd.to_datetime(df["timestamp"], utc=True)
    lead = lead.rename(columns={"timestamp": "ts_utc", "ret_1_atr": "btc_ret_1_atr", "ret_3_atr": "btc_ret_3_atr",
                                "taker_delta": "btc_taker_delta", "is_climax_bull": "btc_climax_bull",
                                "is_climax_bear": "btc_climax_bear"})
    lead["ts_utc"] = pd.to_datetime(lead["ts_utc"], utc=True)
    df = df.merge(lead.drop_duplicates("ts_utc"), on="ts_utc", how="left")
    df["coin_vs_btc_div1"] = df["ret_1_atr"] - df["btc_ret_1_atr"].fillna(0.0)
    df["coin_vs_btc_div3"] = df["ret_3_atr"] - df["btc_ret_3_atr"].fillna(0.0)
    df = df.sort_values("ts_utc").reset_index(drop=True)
    df["doc_win"] = np.where(df["doc_dir"] == 1, df["target_up"], df["target_down"]).astype(int)
    df["year"] = df["ts_utc"].dt.year
    base = [c for c in select_clean_features(df) if c not in ("doc_win", "year") and not c.startswith("doc_")
            and not c.endswith(("_call", "_put"))]
    print(f"[v6] eventos={len(df)} features_base={len(base)} preparo={time.time() - t0:.0f}s", flush=True)

    thr_grid = [0.50, 0.52, 0.54, 0.55, 0.56, 0.57, 0.58, 0.60]
    years = [y for y in sorted(df["year"].unique()) if y >= 2021]
    oof, per_year = [], []
    for Y in years:
        tr_all = df[df["year"] < Y]
        te = df[df["year"] == Y]
        sp = int(len(tr_all) * 0.85)
        tr, cal = tr_all.iloc[:sp], tr_all.iloc[sp:]
        cols = [c for c in base if tr[c].nunique(dropna=True) >= 2]
        Xtr, Xcal, Xte = (doctrine_feature_frame(x, cols) for x in (tr, cal, te))
        models = fit_stage2(Xtr, tr["doc_win"].values, Xcal, cal["doc_win"].values, seed=600 + int(Y))
        pc, pt = predict_stage2(models, Xcal), predict_stage2(models, Xte)
        best = None
        for thr in thr_grid:
            m = pc >= thr
            if m.sum() < 200:
                continue
            s = summarize(cal["doc_win"].values[m], cal["target_tie"].values[m].astype(int))
            key = (s["wilson95_digital"][0] > BE86, s["wr_digital"] * min(1.0, m.sum() / 2000))
            if best is None or key > best[0]:
                best = (key, thr)
        thr_sel = best[1] if best else 0.54
        o = te[["ts_utc", "symbol", "doc_dir", "doc_tag", "doc_win", "target_tie", "hour_brt"]].copy()
        o["p_win"], o["thr_sel"], o["year"] = pt, thr_sel, Y
        oof.append(o)
        m = pt >= thr_sel
        s = summarize(te["doc_win"].values[m], te["target_tie"].values[m].astype(int))
        raw = summarize(te["doc_win"].values, te["target_tie"].values.astype(int))
        per_year.append({"year": int(Y), "thr_sel": thr_sel, "v6": s, "doutrina_pura": raw})
        print(f"[v6] {Y}: thr={thr_sel} v6={s['trades']} trades {s['wr_digital']:.4f} (Wilson {s['wilson95_digital']}) | doutrina pura {raw['wr_digital']:.4f}", flush=True)
    oof = pd.concat(oof, ignore_index=True)
    oof.to_parquet(ROOT / "reports" / "v6_long_crypto_oof.parquet")
    sel = oof["p_win"].values >= oof["thr_sel"].values
    w, t = oof["doc_win"].values, oof["target_tie"].values.astype(int)
    honest = summarize(w[sel], t[sel])
    frontier = [{"thr": thr, **summarize(w[oof["p_win"].values >= thr], t[oof["p_win"].values >= thr])} for thr in thr_grid]
    by_tag = {tg: summarize(w[sel & (oof["doc_tag"].values == tg)], t[sel & (oof["doc_tag"].values == tg)]) for tg in TRIGGERS}
    by_sym = {s: summarize(w[sel & (oof["symbol"].values == s)], t[sel & (oof["symbol"].values == s)]) for s in oof["symbol"].unique()}

    # modelo final: tudo menos os ultimos 15% (calibracao)
    sp = int(len(df) * 0.85)
    cols = [c for c in base if df.iloc[:sp][c].nunique(dropna=True) >= 2]
    Xtr, Xcal = doctrine_feature_frame(df.iloc[:sp], cols), doctrine_feature_frame(df.iloc[sp:], cols)
    models = fit_stage2(Xtr, df.iloc[:sp]["doc_win"].values, Xcal, df.iloc[sp:]["doc_win"].values, seed=777)
    thr_final = float(np.median([p["thr_sel"] for p in per_year]))
    bundle = {"version": "v6_long_crypto", "base_cols": cols, "feature_columns": list(Xtr.columns), "lgbm": models[0],
              "lr": models[1], "calibrator": models[2], "threshold": thr_final}
    with open(ROOT / "models" / "model_v6_long_crypto.pkl", "wb") as fh:
        pickle.dump(bundle, fh)
    imp = pd.Series(models[0].feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    rep = {"version": "v6_long_crypto", "events": int(len(df)), "symbols": sorted(df["symbol"].unique().tolist()),
           "honest_oos_all_years": honest, "per_year": per_year, "frontier_ex_post": frontier,
           "honest_by_tag": by_tag, "honest_by_symbol": by_sym, "threshold_final": thr_final,
           "top_features": [[k, int(v)] for k, v in imp.head(25).items()], "elapsed_s": round(time.time() - t0)}
    (ROOT / "reports" / "model_report_v6_long_crypto.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"honest": honest, "thr_final": thr_final, "frontier": frontier}, indent=1), flush=True)


if __name__ == "__main__":
    main()
