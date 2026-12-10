"""v9 multiativo: aprende com ~60 criptos (5 anos) + as 4 principais; avalia so nas velas de ETH/BTC (as que operamos).

Features = base do v7 + bloco A (literatura) + BTC lider (mesmas do v8a, sem indices, que so existem para as 4).
Treino: ativos principais completos; demais amostrados em 35% das linhas (memoria). Empates fora do alvo.
Walk-forward anual 2023..2026 (treina anos < Y, calibra os ultimos 15%, testa Y). Comparacao: v8a treinado so nas 4,
nas mesmas linhas de teste. Salva model_v9_multi.pkl so se superar o v8a em ETH/BTC no conjunto 2025-2026.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
H = ROOT / "data" / "history_max"
CACHE = H / "v9_cache"
CACHE.mkdir(parents=True, exist_ok=True)
CORE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
PARAMS = dict(n_estimators=1200, learning_rate=0.03, num_leaves=63, max_depth=7, min_child_samples=800,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_alpha=5.0, reg_lambda=25.0, n_jobs=16, verbose=-1)


def build(path: str) -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from doctrine import doctrine_signals
    from features import build_features
    from features_v8 import block_a
    from train_model import add_sequence_and_anatomy_lags
    from train_model_v4_alpha import add_institutional_and_vol_features
    from train_model_v6_long_crypto import taker_features
    p = Path(path)
    sym = p.stem.replace("_5m", "")
    out = CACHE / f"{sym}.parquet"
    if out.exists():
        return f"{sym}: cache"
    raw = pd.read_parquet(p).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw[raw["timestamp"] >= pd.Timestamp("2021-06-01", tz="UTC")].reset_index(drop=True)
    rng = np.random.default_rng(abs(hash(sym)) % 2**32)
    parts = []
    for y in sorted(raw["timestamp"].dt.year.unique()):
        idx = np.where((raw["timestamp"].dt.year == y).values)[0]
        if len(idx) < 3000:
            continue
        blk = raw.iloc[max(0, idx[0] - 2000): idx[-1] + 2].reset_index(drop=True)
        f = build_features(blk[["timestamp", "open", "high", "low", "close", "volume"]].copy()).reset_index(drop=True)
        for c in ("quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
            f[c] = blk[c].values
        f = add_sequence_and_anatomy_lags(f)
        f = add_institutional_and_vol_features(f)
        f = taker_features(f)
        sig = doctrine_signals(f)
        for c in ("doc_dir", "doc_n", "doc_rng_mult", "doc_streak", "doc_mtf_align"):
            f[c] = sig[c].values
        a = block_a(f)
        f = pd.concat([f, a], axis=1)
        nxt_o, nxt_c = f["open"].shift(-1), f["close"].shift(-1)
        f["y_up"] = (nxt_c > nxt_o).astype(np.int8)
        f["y_tie"] = (nxt_c == nxt_o).astype(np.int8)
        valid = ((f["timestamp"].shift(-1) - f["timestamp"]) == pd.Timedelta(minutes=5)) & (f["timestamp"].dt.year == y) & (f["bars_since_start"] >= 300)
        f = f[valid]
        if sym not in CORE:
            f = f[rng.random(len(f)) < 0.35]
        num = f.select_dtypes(include=[np.number, bool]).columns.difference(["y_up", "y_tie"])
        f[num] = f[num].astype("float32")
        parts.append(f)
    if not parts:
        return f"{sym}: sem dados"
    df = pd.concat(parts, ignore_index=True)
    df["symbol"] = sym
    df.to_parquet(out, index=False)
    return f"{sym}: {len(df):,} linhas"


def main():
    t0 = time.time()
    from train_model import PlattCalibrator
    from train_model_v4_alpha import select_clean_features
    from train_model_v5_doctrine import summarize
    files = [str(H / f"{s}_5m.parquet") for s in CORE] + sorted(str(p) for p in (H / "multi").glob("*_5m.parquet"))
    files += [str(H / f"{s}_5m.parquet") for s in ("BNBUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT")]
    with ProcessPoolExecutor(max_workers=12) as ex:
        for fu in as_completed([ex.submit(build, f) for f in files]):
            print(fu.result(), flush=True)
    frames = [pd.read_parquet(p) for p in CACHE.glob("*.parquet")]
    df = pd.concat(frames, ignore_index=True)
    btc = df[df["symbol"] == "BTCUSDT"][["timestamp", "ret_1_atr", "ret_3_atr", "taker_delta", "is_climax_bull", "is_climax_bear"]].rename(
        columns={"ret_1_atr": "btc_ret_1_atr", "ret_3_atr": "btc_ret_3_atr", "taker_delta": "btc_taker_delta",
                 "is_climax_bull": "btc_climax_bull", "is_climax_bear": "btc_climax_bear"})
    df = df.merge(btc, on="timestamp", how="left")
    df["coin_vs_btc_div1"] = df["ret_1_atr"] - df["btc_ret_1_atr"].fillna(0)
    df["coin_vs_btc_div3"] = df["ret_3_atr"] - df["btc_ret_3_atr"].fillna(0)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["year"] = pd.to_datetime(df["timestamp"], utc=True).dt.year
    feats = [c for c in select_clean_features(df) if c not in ("y_up", "y_tie", "year")]
    feats = list(dict.fromkeys(feats))
    core_mask = df["symbol"].isin(["ETHUSDT", "BTCUSDT"]).values
    print(f"[v9] linhas={len(df):,} ativos={df['symbol'].nunique()} features={len(feats)} ({time.time() - t0:.0f}s)", flush=True)
    res = {}
    for name, train_mask in (("v9_multi", np.ones(len(df), bool)), ("v8a_4ativos", df["symbol"].isin(CORE).values)):
        oof = []
        for Y in range(2023, 2027):
            tr_all = df[train_mask & (df["year"] < Y).values & (df["y_tie"] == 0).values]
            te = df[core_mask & (df["year"] == Y).values]
            sp = int(len(tr_all) * 0.85)
            m = lgb.LGBMClassifier(random_state=Y, **PARAMS)
            m.fit(tr_all.iloc[:sp][feats], tr_all.iloc[:sp]["y_up"], eval_set=[(tr_all.iloc[sp:][feats], tr_all.iloc[sp:]["y_up"])],
                  callbacks=[lgb.early_stopping(80, verbose=False)])
            pc = PlattCalibrator().fit(m.predict_proba(tr_all.iloc[sp:][feats])[:, 1], tr_all.iloc[sp:]["y_up"].values)
            o = te[["timestamp", "symbol", "y_up", "y_tie"]].copy()
            o["p_up"] = pc.predict(m.predict_proba(te[feats])[:, 1])
            o["year"] = Y
            oof.append(o)
            conf = np.maximum(o["p_up"], 1 - o["p_up"])
            win = np.where(o["p_up"] >= 0.5, o["y_up"] == 1, (o["y_up"] == 0) & (o["y_tie"] == 0)).astype(int)
            for thr in (0.545, 0.56):
                mk = conf >= thr
                s = summarize(win[mk], o["y_tie"].values[mk].astype(int))
                res[f"{name}|{Y}|{thr}"] = [s["trades"], s["wr_digital"]]
            print(f"[{name}] {Y}: >=0,56 {res[f'{name}|{Y}|0.56']} >=0,545 {res[f'{name}|{Y}|0.545']} ({time.time() - t0:.0f}s)", flush=True)
        pd.concat(oof).to_parquet(ROOT / "reports" / f"v9cmp_oof_{name}.parquet", index=False)
    (ROOT / "reports" / "model_v9_comparison.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def score(name):
        return sum(res[f"{name}|{y}|0.56"][0] * (res[f"{name}|{y}|0.56"][1] - 0.5376) for y in (2025, 2026))
    better = score("v9_multi") > score("v8a_4ativos")
    print(f"[v9] score v9={score('v9_multi'):.1f} v8a={score('v8a_4ativos'):.1f} -> {'PROMOVER' if better else 'manter v8'}", flush=True)
    if better:
        tr_all = df[(df["y_tie"] == 0).values]
        cut = pd.to_datetime(tr_all["timestamp"], utc=True).max() - pd.Timedelta(days=30)
        tr, cal = tr_all[pd.to_datetime(tr_all["timestamp"], utc=True) < cut], tr_all[pd.to_datetime(tr_all["timestamp"], utc=True) >= cut]
        m = lgb.LGBMClassifier(random_state=9, **PARAMS)
        m.fit(tr[feats], tr["y_up"], eval_set=[(cal[feats], cal["y_up"])], callbacks=[lgb.early_stopping(80, verbose=False)])
        pc = PlattCalibrator().fit(m.predict_proba(cal[feats])[:, 1], cal["y_up"].values)
        with open(ROOT / "models" / "model_v9_multi.pkl", "wb") as fh:
            pickle.dump({"version": "v9_multi", "features": feats, "lgbm": m, "calibrator": pc}, fh)
    print(f"[v9] fim {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
