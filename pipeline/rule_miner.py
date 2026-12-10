"""Minerador sistematico de regras (pares de indicadores) no historico longo 2019-2026.

Para cada serie e ano: features causais; cada feature vira 8 faixas (bordas fixas aprendidas em 2019-2020).
Conta, para cada indicador isolado e para cada PAR de indicadores (faixa_i x faixa_j), quantas proximas velas
subiram / cairam / empataram, separando DESCOBERTA (2019-2023) e TESTE (2024-2026).
A direcao de cada celula e escolhida so na descoberta; o teste nunca influencia a escolha.
Memoria baixa: so contagens agregadas (numpy bincount), nada de guardar 18M linhas.

Uso: python rule_miner.py [workers]   -> reports/rule_miner_<mercado>.parquet e reports/rule_miner.md
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
HIST = ROOT / "data" / "history_max"
PART = ROOT / "reports" / "rule_miner_parts"
PART.mkdir(parents=True, exist_ok=True)
EDGES_FILE = ROOT / "reports" / "rule_miner_edges.json"
QS = [0.02, 0.10, 0.30, 0.50, 0.70, 0.90, 0.98]
NB = len(QS) + 1
TEST_FROM = 2024

FEATS = ["ret_1_atr", "ret_3_atr", "ret_6_atr", "range_vs_atr", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
         "close_pos_in_range", "color_streak", "rsi_7", "rsi_14", "stoch_k", "cci_14", "bb_pos", "bb_width",
         "dist_ema_21_atr", "dist_ema_50_atr", "dist_ema_200_atr", "adx_14", "macd_hist_atr", "m15_rsi14", "h1_rsi14",
         "atr_rel_24", "vol_ratio_5_50", "gk_vol_z24", "support_dist_atr_72", "resistance_dist_atr_72",
         "minute", "hour_utc", "dow", "ret_atr_lag1", "range_atr_lag1", "rng_vs_prior_atr", "vol_z24"]
CRYPTO_EXTRA = ["taker_buy_ratio", "num_trades_z24", "avg_trade_size_z24", "cvd_6"]
CAT = {"minute": list(range(0, 60, 5)), "hour_utc": list(range(24)), "dow": list(range(7)), "color_streak": None}


def feature_frame(blk: pd.DataFrame, crypto: bool) -> pd.DataFrame:
    from features import build_features
    from train_model import add_sequence_and_anatomy_lags
    from train_model_v4_alpha import add_institutional_and_vol_features

    f = build_features(blk[["timestamp", "open", "high", "low", "close", "volume"]].copy()).reset_index(drop=True)
    if crypto:
        for c in ("quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
            f[c] = blk[c].values
    f = add_sequence_and_anatomy_lags(f)
    f = add_institutional_and_vol_features(f)
    if crypto:
        from train_model_v6_long_crypto import taker_features
        f = taker_features(f)
    f["macd_hist_atr"] = f["macd_hist"] / f["atr_14"].replace(0, np.nan)
    f["hour_utc"] = pd.to_datetime(f["timestamp"], utc=True).dt.hour
    v = f["volume"].astype(float)
    f["vol_z24"] = (v - v.rolling(24).mean()) / v.rolling(24).std().replace(0, np.nan)
    nxt_o, nxt_c = f["open"].shift(-1), f["close"].shift(-1)
    f["y"] = np.where(nxt_c > nxt_o, 1, np.where(nxt_c < nxt_o, 0, 2))
    f["valid"] = ((f["timestamp"].shift(-1) - f["timestamp"]) == pd.Timedelta(minutes=5)) & (f["bars_since_start"] >= 300)
    return f


def binize(f: pd.DataFrame, feats: list[str], edges: dict) -> np.ndarray:
    out = np.zeros((len(f), len(feats)), dtype=np.int16)
    for j, c in enumerate(feats):
        x = f[c].to_numpy(dtype=float)
        if c in ("minute", "hour_utc", "dow"):
            b = np.nan_to_num(x, nan=0).astype(int)
            if c == "minute":
                b = b // 5
        elif c == "color_streak":
            b = np.clip(np.nan_to_num(x, nan=0), -5, 5).astype(int) + 5
        else:
            b = np.searchsorted(np.asarray(edges[c]), x)
            b[np.isnan(x)] = NB  # faixa extra "sem valor"
        out[:, j] = b
    return out


def nbins(c: str) -> int:
    return {"minute": 12, "hour_utc": 24, "dow": 7, "color_streak": 11}.get(c, NB + 1)


def learn_edges() -> dict:
    if EDGES_FILE.exists():
        return json.loads(EDGES_FILE.read_text(encoding="utf-8"))
    edges = {}
    for market, sym in (("cripto", "BTCUSDT"), ("forex", "EURUSD")):
        raw = pd.read_parquet(HIST / f"{sym}_5m.parquet")
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
        blk = raw[raw["timestamp"].dt.year <= 2020].reset_index(drop=True)
        f = feature_frame(blk, market == "cripto")
        feats = FEATS + (CRYPTO_EXTRA if market == "cripto" else [])
        edges[market] = {c: [float(v) for v in np.nanquantile(f[c].to_numpy(dtype=float), QS)]
                         for c in feats if c not in CAT}
    EDGES_FILE.write_text(json.dumps(edges, indent=1), encoding="utf-8")
    return edges


def process(path: str, edges_all: dict) -> str:
    p = Path(path)
    sym = p.stem.replace("_5m", "")
    out = PART / f"{sym}.npz"
    if out.exists():
        return f"{sym}: cache"
    crypto = sym.endswith("USDT")
    market = "cripto" if crypto else "forex"
    edges = edges_all[market]
    feats = FEATS + (CRYPTO_EXTRA if crypto else [])
    pairs = list(itertools.combinations(range(len(feats)), 2))
    raw = pd.read_parquet(p).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    nb = [nbins(c) for c in feats]
    single = {split: [np.zeros((nb[j], 3), dtype=np.int64) for j in range(len(feats))] for split in ("train", "test")}
    pair = {split: [np.zeros((nb[a] * nb[b], 3), dtype=np.int64) for a, b in pairs] for split in ("train", "test")}
    t0 = time.time()
    for y in sorted(raw["timestamp"].dt.year.unique()):
        idx = np.where((raw["timestamp"].dt.year == y).values)[0]
        if len(idx) < 2000:
            continue
        blk = raw.iloc[max(0, idx[0] - 600): idx[-1] + 2].reset_index(drop=True)
        f = feature_frame(blk, crypto)
        keep = (f["valid"] & (f["timestamp"].dt.year == y)).to_numpy()
        B = binize(f, feats, edges)[keep]
        yv = f["y"].to_numpy()[keep]
        split = "test" if y >= TEST_FROM else "train"
        for j in range(len(feats)):
            single[split][j] += np.stack([np.bincount(B[:, j], weights=(yv == k), minlength=nb[j]) for k in (1, 0, 2)], 1).astype(np.int64)
        for k_, (a, b) in enumerate(pairs):
            code = B[:, a].astype(np.int64) * nb[b] + B[:, b]
            m = nb[a] * nb[b]
            pair[split][k_] += np.stack([np.bincount(code, weights=(yv == k), minlength=m) for k in (1, 0, 2)], 1).astype(np.int64)
    np.savez_compressed(out, feats=np.array(feats), pairs=np.array(pairs),
                        **{f"s_{sp}_{j}": single[sp][j] for sp in single for j in range(len(feats))},
                        **{f"p_{sp}_{k}": pair[sp][k] for sp in pair for k in range(len(pairs))})
    return f"{sym}: ok em {time.time() - t0:.0f}s"


def wilson_low(w, n, z=1.96):
    n = np.maximum(n, 1)
    p = w / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def aggregate() -> None:
    files = sorted(PART.glob("*.npz"))
    rows = []
    groups = {}
    for fp in files:
        sym = fp.stem
        groups.setdefault("cripto" if sym.endswith("USDT") else "forex", []).append(fp)
        groups.setdefault(sym, []).append(fp)
    for grp, fps in groups.items():
        acc: dict[str, np.ndarray] = {}
        feats = None
        pairs = None
        for fp in fps:
            z = np.load(fp)
            feats = list(z["feats"])
            pairs = [tuple(x) for x in z["pairs"]]
            for k in z.files:
                if k.startswith(("s_", "p_")):
                    acc[k] = acc.get(k, 0) + z[k]
        def emit(kind, name, tr, te, labels):
            n_tr = tr.sum(1)
            dir_call = tr[:, 0] >= tr[:, 1]
            w_tr = np.where(dir_call, tr[:, 0], tr[:, 1])
            n_te = te.sum(1)
            w_te = np.where(dir_call, te[:, 0], te[:, 1])
            ok = (n_tr >= 800) & (n_te >= 300)
            for i in np.where(ok)[0]:
                wr_tr = w_tr[i] / n_tr[i]
                if wr_tr < 0.54:
                    continue
                rows.append({"grupo": grp, "tipo": kind, "regra": name, "celula": labels(i), "dir": "CALL" if dir_call[i] else "PUT",
                             "n_desc": int(n_tr[i]), "wr_desc": round(float(wr_tr), 4), "n_teste": int(n_te[i]),
                             "wr_teste": round(float(w_te[i] / n_te[i]), 4),
                             "wilson_teste": round(float(wilson_low(w_te[i], n_te[i])), 4),
                             "empates_teste": round(float(te[i, 2] / n_te[i]), 4)})
        for j, c in enumerate(feats):
            emit("unica", c, acc[f"s_train_{j}"], acc[f"s_test_{j}"], lambda i: str(i))
        for k, (a, b) in enumerate(pairs):
            nbb = nbins(feats[b])
            emit("par", f"{feats[a]} x {feats[b]}", acc[f"p_train_{k}"], acc[f"p_test_{k}"],
                 lambda i, nbb=nbb: f"{i // nbb},{i % nbb}")
    df = pd.DataFrame(rows).sort_values("wilson_teste", ascending=False)
    df.to_parquet(ROOT / "reports" / "rule_miner_results.parquet", index=False)
    md = ["# Minerador de regras (pares de indicadores) 2019-2026", "",
          "Direcao e selecao feitas so em 2019-2023 (descoberta, WR >= 54%, n >= 800). Teste 2024-2026 intocado.",
          f"Hipoteses que passaram na descoberta: {len(df):,}. Breakeven 86% = 53,76%.", ""]
    for grp in ["cripto", "forex", "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]:
        g = df[df["grupo"] == grp]
        if g.empty:
            continue
        hit = (g["wr_teste"] > 0.5376).mean()
        md += [f"## {grp}: {len(g)} regras; {hit:.0%} delas ficaram acima do breakeven no teste", "",
               "| tipo | regra | celula | dir | n desc | WR desc | n teste | WR teste | Wilson teste | empates |",
               "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for _, r in g.head(25).iterrows():
            md.append(f"| {r.tipo} | {r.regra} | {r.celula} | {r.dir} | {r.n_desc} | {r.wr_desc:.2%} | {r.n_teste} | {r.wr_teste:.2%} | {r.wilson_teste:.2%} | {r.empates_teste:.1%} |")
        md.append("")
    (ROOT / "reports" / "rule_miner.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:60]), flush=True)


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
    if "--aggregate" not in sys.argv:
        edges = learn_edges()
        print("[miner] bordas prontas", flush=True)
        files = sorted(str(p) for p in HIST.glob("*_5m.parquet"))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process, f, edges) for f in files]
            for fu in as_completed(futs):
                try:
                    print(fu.result(), flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"erro: {e}", flush=True)
    aggregate()
