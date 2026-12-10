"""Retreino do v8b com dados recentes. Compara esquemas em novembro/2026 (nao visto por nenhum dos dois):
  O (antigo): treina nos 85% mais antigos (< nov), calibra no resto;
  R (recente): treina < 2026-10-01, calibra outubro, testa novembro.
O vencedor e retreinado ate o fim dos dados (treina < ultimos 30 dias, calibra nos ultimos 30 dias).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
from train_model import PlattCalibrator  # noqa: E402
from train_model_v5_doctrine import summarize  # noqa: E402
from train_model_v8 import PARAMS, load  # noqa: E402


def fit(tr, cal, feats, seed):
    tr, cal = tr[tr["y_tie"] == 0], cal[cal["y_tie"] == 0]
    m = lgb.LGBMClassifier(random_state=seed, **PARAMS)
    m.fit(tr[feats], tr["y_up"], eval_set=[(cal[feats], cal["y_up"])], callbacks=[lgb.early_stopping(60, verbose=False)])
    pc = PlattCalibrator().fit(m.predict_proba(cal[feats])[:, 1], cal["y_up"].values)
    return m, pc


def evaluate(m, pc, te, feats):
    p = pc.predict(m.predict_proba(te[feats])[:, 1])
    conf = np.maximum(p, 1 - p)
    win = np.where(p >= 0.5, te["y_up"] == 1, (te["y_up"] == 0) & (te["y_tie"] == 0)).astype(int)
    out = {}
    for thr in (0.545, 0.56, 0.58):
        for sym in ("ETHUSDT", "BTCUSDT"):
            mk = (conf >= thr) & (te["symbol"] == sym).values
            s = summarize(win[mk], te["y_tie"].values[mk].astype(int))
            out[f"{sym}|{thr}"] = [s["trades"], s["wr_digital"]]
    return out


if __name__ == "__main__":
    t0 = time.time()
    df, base, a_cols, b_cols = load()
    feats = pickle.load(open(ROOT / "models" / "model_v8b.pkl", "rb"), fix_imports=True)["features"] if False else base + a_cols + b_cols
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
    nov = pd.Timestamp("2026-11-01", tz="UTC")
    te = df[df["ts"] >= nov]
    pre = df[df["ts"] < nov]
    sp = int(len(pre) * 0.85)
    mO, pO = fit(pre.iloc[:sp], pre.iloc[sp:], feats, 81)
    rO = evaluate(mO, pO, te, feats)
    oct1 = pd.Timestamp("2026-10-01", tz="UTC")
    mR, pR = fit(pre[pre["ts"] < oct1], pre[pre["ts"] >= oct1], feats, 82)
    rR = evaluate(mR, pR, te, feats)
    print("novembro (nao visto)  esquema O:", rO, flush=True)
    print("novembro (nao visto)  esquema R:", rR, flush=True)
    score = lambda r: sum(n * (w - 0.5376) for n, w in r.values() if n)  # noqa: E731  lucro esperado aproximado
    winner = "R" if score(rR) > score(rO) else "O"
    last = df["ts"].max()
    if winner == "R":
        cut = last - pd.Timedelta(days=30)
        m, pc = fit(df[df["ts"] < cut], df[df["ts"] >= cut], feats, 88)
    else:
        sp = int(len(df) * 0.85)
        m, pc = fit(df.iloc[:sp], df.iloc[sp:], feats, 88)
    shutil.copy(ROOT / "models" / "model_v8b.pkl", ROOT / "models" / "model_v8b_backup_20261127.pkl")
    with open(ROOT / "models" / "model_v8b.pkl", "wb") as fh:
        pickle.dump({"version": f"v8b_retrain_{winner}", "features": feats, "lgbm": m, "calibrator": pc,
                     "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"], "data_until": str(last)}, fh)
    rep = {"novembro_O": rO, "novembro_R": rR, "vencedor": winner, "dados_ate": str(last), "elapsed_s": round(time.time() - t0)}
    (ROOT / "reports" / "retrain_v8b.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1), flush=True)
