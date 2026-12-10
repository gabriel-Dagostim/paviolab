"""Coletor ao vivo: livro de ofertas COMPLETO (diff depth 100 ms, reconstruido localmente), fluxo trade a trade por
segundo e mempool do Bitcoin. Para BTC e ETH. Saida por dia em data/history_max/live_l2/<SYM>/<data>_{book,flow}.parquet
e data/history_max/live_l2/mempool_<data>.parquet. Gratis, sem chave.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

OUT = (LAB_ROOT / "data" / "history_max" / "live_l2")
OUT.mkdir(parents=True, exist_ok=True)
SYMS = ["BTCUSDT", "ETHUSDT"]
S = requests.Session()


class Book:
    def __init__(self, sym):
        self.sym, self.bids, self.asks, self.last_u, self.ready = sym, {}, {}, 0, False
        self.buffer = []
        self.lock = threading.Lock()

    def snapshot(self):
        d = S.get("https://api.binance.com/api/v3/depth", params={"symbol": self.sym, "limit": 5000}, timeout=10).json()
        with self.lock:
            self.bids = {float(p): float(q) for p, q in d["bids"]}
            self.asks = {float(p): float(q) for p, q in d["asks"]}
            self.last_u = d["lastUpdateId"]
            self.ready = True
            self.buffer = [e for e in self.buffer if e["u"] > self.last_u]
            for e in self.buffer:
                self._apply(e)
            self.buffer = []

    def _apply(self, e):
        for p, q in e["b"]:
            p, q = float(p), float(q)
            if q == 0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q
        for p, q in e["a"]:
            p, q = float(p), float(q)
            if q == 0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q
        self.last_u = e["u"]

    def on_diff(self, e):
        with self.lock:
            if not self.ready:
                self.buffer.append(e)
                return
            if e["u"] <= self.last_u:
                return
            if e["U"] > self.last_u + 1:  # perdeu mensagens: refaz o snapshot
                self.ready = False
                self.buffer = [e]
                threading.Thread(target=self.snapshot, daemon=True).start()
                return
            self._apply(e)

    def features(self):
        with self.lock:
            if not self.ready or not self.bids or not self.asks:
                return None
            bb, ba = max(self.bids), min(self.asks)
            mid = (bb + ba) / 2
            out = {"mid": mid, "spread_bps": (ba - bb) / mid * 1e4, "bid1": self.bids[bb], "ask1": self.asks[ba]}
            for bps in (5, 10, 25):
                lo, hi = mid * (1 - bps / 1e4), mid * (1 + bps / 1e4)
                bq = sum(q for p, q in self.bids.items() if p >= lo)
                aq = sum(q for p, q in self.asks.items() if p <= hi)
                out[f"imb{bps}"] = (bq - aq) / (bq + aq) if bq + aq > 0 else 0.0
                out[f"depth{bps}"] = bq + aq
            out["microprice_off_bps"] = ((ba * self.bids[bb] + bb * self.asks[ba]) / (self.bids[bb] + self.asks[ba]) - mid) / mid * 1e4
            return out


BOOKS = {s: Book(s) for s in SYMS}
FLOW = {s: defaultdict(lambda: [0.0, 0.0, 0, 0.0]) for s in SYMS}
FLOCK = threading.Lock()
ROWS = {s: {"book": [], "flow": []} for s in SYMS}


def ws_run():
    import websocket
    streams = "/".join([f"{s.lower()}@depth@100ms" for s in SYMS] + [f"{s.lower()}@aggTrade" for s in SYMS])

    def on_msg(_ws, msg):
        d = json.loads(msg)
        st, data = d.get("stream", ""), d.get("data", {})
        if "@depth" in st:
            BOOKS[data["s"]].on_diff(data)
        elif "@aggTrade" in st:
            sec = int(data["T"]) // 1000
            usd = float(data["p"]) * float(data["q"])
            with FLOCK:
                r = FLOW[data["s"]][sec]
                if data["m"]:
                    r[1] += usd
                else:
                    r[0] += usd
                r[2] += 1
                r[3] = max(r[3], usd)
    while True:
        try:
            for b in BOOKS.values():
                b.ready = False
            ws = websocket.WebSocketApp(f"wss://stream.binance.com:9443/stream?streams={streams}", on_message=on_msg,
                                        on_open=lambda _w: [threading.Thread(target=b.snapshot, daemon=True).start() for b in BOOKS.values()])
            ws.run_forever(ping_interval=60, ping_timeout=20)
        except Exception:
            pass
        time.sleep(3)


def flush(force=False):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for s in SYMS:
        for kind in ("book", "flow"):
            rows = ROWS[s][kind]
            if rows and (force or len(rows) >= 600):
                p = OUT / s / f"{day}_{kind}.parquet"
                p.parent.mkdir(parents=True, exist_ok=True)
                df = pd.DataFrame(rows)
                if p.exists():
                    df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
                df.to_parquet(p, index=False)
                ROWS[s][kind] = []


def mempool_loop():
    rows = []
    while True:
        try:
            m = S.get("https://mempool.space/api/mempool", timeout=10).json()
            f = S.get("https://mempool.space/api/v1/fees/recommended", timeout=10).json()
            rows.append({"timestamp": pd.Timestamp.now(tz="UTC"), "count": m.get("count"), "vsize": m.get("vsize"),
                         "total_fee": m.get("total_fee"), "fastest_fee": f.get("fastestFee"), "hour_fee": f.get("hourFee")})
            if len(rows) >= 10:
                p = OUT / f"mempool_{datetime.now(timezone.utc):%Y-%m-%d}.parquet"
                df = pd.DataFrame(rows)
                if p.exists():
                    df = pd.concat([pd.read_parquet(p), df], ignore_index=True)
                df.to_parquet(p, index=False)
                rows = []
        except Exception:
            pass
        time.sleep(60)


if __name__ == "__main__":
    threading.Thread(target=ws_run, daemon=True).start()
    threading.Thread(target=mempool_loop, daemon=True).start()
    while True:
        t = time.time()
        sec = int(t) - 1
        ts = pd.Timestamp(sec, unit="s", tz="UTC")
        for s in SYMS:
            fe = BOOKS[s].features()
            if fe:
                ROWS[s]["book"].append({"timestamp": ts, **fe})
            with FLOCK:
                old = [k for k in FLOW[s] if k <= sec]
                for k in sorted(old):
                    b, se, n, mx = FLOW[s].pop(k)
                    ROWS[s]["flow"].append({"timestamp": pd.Timestamp(k, unit="s", tz="UTC"), "buy_usd": b, "sell_usd": se, "n": n, "max_usd": mx})
        flush()
        time.sleep(max(0.05, 1 - (time.time() - t)))
