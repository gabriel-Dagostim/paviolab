"""Laboratorio prospectivo em MASSA (papel, sem clicar na IQ): ~40 criptos x todas as teorias e variantes.

A cada fechamento M5 (relogio da Binance):
  1. baixa 400 velas de cada ativo; calcula em paralelo (processos) doutrina, 40 teorias Antigravity,
     22 teorias sim10 e ~120 variantes de parametros (com/sem vetos) na vela recem-fechada;
  2. preco de entrada real = vela de 1 s da Binance em +3 s (o executor rapido entra em ~1-4 s);
  3. na vela seguinte liquida com o fechamento real (Digital: empate = derrota);
  4. placar com Wilson por teoria, por teoria x ativo e por familia/veto; seletor Thompson (aprende com os
     resultados futuros) escolhe 1 sinal por vela e e avaliado tambem.
Saidas: live_demo/paper_v2_rows.jsonl, live_demo/paper_v2_scoreboard.json, live_demo/paper_v2_state.json
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = LAB_ROOT
sys.path.insert(0, str(ROOT / "src"))
BRT = timezone(timedelta(hours=-3))
LIVE = ROOT / "live_demo"
ROWS = LIVE / "paper_v2_rows.jsonl"
SB = LIVE / "paper_v2_scoreboard.json"
STATE = LIVE / "paper_v2_state.json"
EXCL = ("USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "EUR", "UP", "DOWN", "BULL", "BEAR", "PAXG", "WBTC", "USD1", "XUSD")
S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=64))
_OFF = {"v": 0.0}


def sync_clock():
    v = []
    for _ in range(3):
        t0 = time.time()
        st = S.get("https://api.binance.com/api/v3/time", timeout=5).json()["serverTime"] / 1000
        v.append((t0 + time.time()) / 2 - st)
    _OFF["v"] = float(np.median(v))


def now_real():
    return time.time() - _OFF["v"]


def sleep_until(t):
    while (d := t - now_real()) > 0:
        time.sleep(min(d, 5))


def universe(n: int = 40) -> list[str]:
    t = S.get("https://api.binance.com/api/v3/ticker/24hr", timeout=15).json()
    def ok(x):
        base = x["symbol"][:-4]
        if not x["symbol"].endswith("USDT") or any(base.endswith(e) or base == e for e in EXCL):
            return False
        if base.endswith("B") and len(base) >= 5:      # acoes tokenizadas (NVDAB, SOXLB...)
            return False
        if 0.97 <= float(x["lastPrice"]) <= 1.03 and abs(float(x["priceChangePercent"])) < 0.5:  # stablecoins
            return False
        return int(x.get("count", 0)) > 20000
    rows = [x for x in t if ok(x)]
    rows.sort(key=lambda x: -float(x["quoteVolume"]))
    syms = [x["symbol"] for x in rows[:n]]
    for core in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"):
        if core not in syms:
            syms.append(core)
    return syms


def low_tie(syms: list[str]) -> list[str]:
    """Remove ativos com tick grosso (muitas velas com close == open -> empate = derrota no Digital)."""
    keep = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        for s_, d in zip(syms, ex.map(lambda x: klines(x, 300), syms)):
            if d is not None and len(d) > 100 and float((d["close"] == d["open"]).mean()) <= 0.06:
                keep.append(s_)
    return keep


def klines(sym: str, limit: int = 400, interval: str = "5m", start: int | None = None) -> pd.DataFrame | None:
    try:
        p = {"symbol": sym, "interval": interval, "limit": limit}
        if start is not None:
            p["startTime"] = start
        rows = S.get("https://api.binance.com/api/v3/klines", params=p, timeout=8).json()
        df = pd.DataFrame([(int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[7]), int(k[8]),
                            float(k[9]), float(k[10])) for k in rows],
                          columns=["ot", "open", "high", "low", "close", "volume", "quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"])
        df["timestamp"] = pd.to_datetime(df["ot"], unit="ms", utc=True)
        return df.drop(columns=["ot"])
    except Exception:
        return None


# ---------------------------- trabalho por ativo (processo filho) ----------------------------
_MODS: dict = {}


def _init():
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "src"))
    from doctrine import doctrine_signals
    from features import build_features
    from sim10_common import add_sim10_window_features
    from train_model import add_sequence_and_anatomy_lags
    from train_model_v4_alpha import add_institutional_and_vol_features
    from train_model_v6_long_crypto import taker_features
    import theories_antigravity as TA
    import theories_sim10 as S10
    import theory_variants as TV
    _MODS.update(locals())


def compute(args) -> tuple[str, dict, dict]:
    sym, df = args
    m = _MODS
    try:
        f = m["build_features"](df[["timestamp", "open", "high", "low", "close", "volume"]].copy()).reset_index(drop=True)
        for c in ("quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
            f[c] = df[c].values
        f = m["add_sequence_and_anatomy_lags"](f)
        f = m["add_institutional_and_vol_features"](f)
        f = m["taker_features"](f)
        sig = m["doctrine_signals"](f)
        for c in sig.columns:
            f[c] = sig[c].values
        out = {}
        d = int(f["doc_dir"].iloc[-1])
        if d:
            out[f"DOC_{f['doc_tag'].iloc[-1]}"] = d
        for n, fn in m["TA"].THEORIES.items():
            try:
                v = float(fn(f).iloc[-1])
                if v and not np.isnan(v):
                    out[f"AG_{n}"] = int(np.sign(v))
            except Exception:
                pass
        try:
            fs = m["add_sim10_window_features"](f, include_lags=False)
            for n, fn in m["S10"].THEORIES.items():
                v = int(fn(fs).iloc[-1])
                if v:
                    out[f"S10_{n}"] = int(np.sign(v))
        except Exception:
            pass
        for k, v in m["TV"].all_variants(f).items():
            out[f"VAR_{k}"] = v
        ctx = {"atr": float(f["atr_14"].iloc[-1]), "rsi14": round(float(f["rsi_14"].iloc[-1]), 1),
               "adx": round(float(f["adx_14"].iloc[-1]), 1), "close": float(f["close"].iloc[-1])}
        return sym, out, ctx
    except Exception as e:  # noqa: BLE001
        return sym, {}, {"err": str(e)[:100]}


# ---------------------------- placar e seletor ----------------------------
def wilson_low(w, n, z=1.96):
    if n == 0:
        return 0.0
    p = w / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def load_rows() -> pd.DataFrame:
    if not ROWS.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(x) for x in ROWS.read_text(encoding="utf-8").splitlines() if x.strip()])


def scoreboard() -> dict:
    df = load_rows()
    if df.empty:
        return {}
    d3 = df[df["mode"] == "plus3s"]
    out = {"updated_brt": datetime.now(BRT).strftime("%Y-%m-%d %H:%M"), "n_rows": int(len(d3))}

    def agg(g):
        n, w = len(g), int(g["win"].sum())
        nc = int(g["entry_open"].nunique())  # velas distintas: sinais da mesma vela sao correlacionados
        wr_c = float(g.groupby("entry_open")["win"].mean().mean()) if nc else 0.0
        return {"n": n, "wr": round(w / n, 4), "n_velas": nc, "wr_por_vela": round(wr_c, 4),
                "wilson_low_velas": round(float(wilson_low(wr_c * nc, nc)), 4), "empates": round(float(g["tie"].mean()), 4)}
    by_t = {t: agg(g) for t, g in d3.groupby("theory")}
    out["by_theory"] = dict(sorted(by_t.items(), key=lambda kv: -kv[1]["wilson_low_velas"]))
    d3 = d3.assign(fam=d3["theory"].str.split("|").str[0], veto=d3["theory"].str.split("|").str[-1])
    var = d3[d3["theory"].str.startswith("VAR_")]
    out["by_family_veto"] = {f"{a}|{b}": agg(g) for (a, b), g in var.groupby(["fam", "veto"])}
    core = d3[d3["symbol"].isin(["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"])]
    out["by_theory_core4"] = {t: agg(g) for t, g in core.groupby("theory") if len(g) >= 5}
    sel = df[(df["mode"] == "plus3s") & (df.get("selected", False) == True)] if "selected" in df else pd.DataFrame()  # noqa: E712
    out["thompson_selector"] = agg(sel) if len(sel) else {}
    out["all_signals_plus3s"] = agg(d3)
    out["all_signals_open"] = agg(df[df["mode"] == "open"])
    SB.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def thompson_pick(cands: list[dict], stats: dict, rng: np.random.Generator) -> dict | None:
    best, best_s = None, -1
    for c in cands:
        w, n = stats.get(c["theory"], (0, 0))
        s = rng.beta(1 + w + 5.5, 1 + (n - w) + 4.5)  # prior fraco ~55%
        if s > best_s:
            best, best_s = c, s
    return best


def run(minutes: int) -> None:
    end = time.time() + minutes * 60
    sync_clock()
    syms = low_tie(universe(48))
    print(f"[LAB2] inicio {datetime.now(BRT):%H:%M:%S} {len(syms)} ativos, offset {_OFF['v']:+.2f}s", flush=True)
    pending = json.loads(STATE.read_text(encoding="utf-8")).get("pending", []) if STATE.exists() else []
    rng = np.random.default_rng(7)
    stats: dict = {}
    df0 = load_rows()
    if not df0.empty:
        for t, g in df0[df0["mode"] == "plus3s"].groupby("theory"):
            stats[t] = (int(g["win"].sum()), int(len(g)))
    pool = ProcessPoolExecutor(max_workers=14, initializer=_init)
    last_univ = time.time()
    while time.time() < end:
        try:
            nr = pd.Timestamp(now_real(), unit="s", tz="UTC")
            b = nr.floor("5min") + pd.Timedelta(minutes=5)
            sleep_until(b.timestamp() + 1.0)
            if time.time() - last_univ > 3600:
                syms = low_tie(universe(48))
                last_univ = time.time()
            with ThreadPoolExecutor(max_workers=24) as ex:
                data = dict(zip(syms, ex.map(klines, syms)))
            closed = {s: d[d["timestamp"] < b].reset_index(drop=True) for s, d in data.items()
                      if d is not None and len(d) > 300 and (d["timestamp"] == b - pd.Timedelta(minutes=5)).any()}
            # 1) liquida pendencias da vela que acabou de fechar (aberta em b-5min)
            due = [p for p in pending if p["entry_open"] == str(b - pd.Timedelta(minutes=5))]
            if due:
                with open(ROWS, "a", encoding="utf-8") as fh:
                    for p in due:
                        d = closed.get(p["symbol"])
                        if d is None:
                            continue
                        row = d[d["timestamp"] == pd.Timestamp(p["entry_open"])]
                        if row.empty:
                            continue
                        o, c = float(row["open"].iloc[0]), float(row["close"].iloc[0])
                        for mode, en in (("open", o), ("plus3s", p.get("entry_3s"))):
                            if en is None:
                                continue
                            win = int((c > en) if p["dir"] == 1 else (c < en))
                            fh.write(json.dumps({**p, "mode": mode, "entry": en, "close": c, "win": win, "tie": int(c == en)}) + "\n")
                            if mode == "plus3s":
                                w, n = stats.get(p["theory"], (0, 0))
                                stats[p["theory"]] = (w + win, n + 1)
                pending = [p for p in pending if p not in due]
            # 2) novos sinais
            t0 = time.time()
            results = list(pool.map(compute, list(closed.items()), chunksize=1))
            cands = []
            for sym, sg, ctx in results:
                for th, dd in sg.items():
                    cands.append({"symbol": sym, "theory": th, "dir": dd, "entry_open": str(b), **{k: ctx.get(k) for k in ("rsi14", "adx")}})
            pick = thompson_pick([c for c in cands if c["symbol"] in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")], stats, rng)
            # 3) preco real em +3 s (vela de 1 s)
            sig_syms = sorted({c["symbol"] for c in cands})
            ms = int(b.timestamp() * 1000) + 3000
            sleep_until(b.timestamp() + 5)
            with ThreadPoolExecutor(max_workers=24) as ex:
                k1 = dict(zip(sig_syms, ex.map(lambda s: klines(s, 1, "1s", ms), sig_syms)))
            for c in cands:
                k = k1.get(c["symbol"])
                c["entry_3s"] = float(k["close"].iloc[0]) if k is not None and len(k) else None
                c["selected"] = bool(pick is not None and c["symbol"] == pick["symbol"] and c["theory"] == pick["theory"])
            pending.extend(cands)
            STATE.write_text(json.dumps({"pending": pending, "updated_brt": datetime.now(BRT).strftime("%H:%M:%S")}), encoding="utf-8")
            sb = scoreboard()
            print(f"[LAB2 {b.tz_convert(BRT):%H:%M}] ativos={len(closed)} sinais={len(cands)} calc={time.time() - t0:.1f}s "
                  f"liquidados={len(due)} total={sb.get('all_signals_plus3s', {})} seletor={sb.get('thompson_selector', {})}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[LAB2] erro {e}", flush=True)
            traceback.print_exc()
            time.sleep(10)
    pool.shutdown()


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
