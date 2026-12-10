"""Funcoes de pesquisa extraidas do executor privado (sem nenhuma automacao de corretora)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

LAB_ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[1]))
WL_FILE = LAB_ROOT / "reports" / "fast_whitelist.json"

from doctrine import doctrine_signals  # noqa: E402
from features import build_features  # noqa: E402
from train_model import add_sequence_and_anatomy_lags  # noqa: E402
from train_model_v4_alpha import add_institutional_and_vol_features  # noqa: E402
from train_model_v6_long_crypto import taker_features  # noqa: E402


def _rich_features(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV + taker 5m -> features base, anatomia/sequencia, institucionais, fluxo agressor e gatilhos da doutrina."""
    f = build_features(df[["timestamp", "open", "high", "low", "close", "volume"]].copy()).reset_index(drop=True)
    for c in ("quote_volume", "num_trades", "taker_buy_base", "taker_buy_quote"):
        f[c] = df[c].values
    f = add_sequence_and_anatomy_lags(f)
    f = add_institutional_and_vol_features(f)
    f = taker_features(f)
    sig = doctrine_signals(f)
    for c in sig.columns:
        f[c] = sig[c].values
    return f


def whitelist() -> dict:
    """(ativo, teoria) -> prioridade, ignorando combinacoes suspensas."""
    return {(r["symbol"], r["tag"]): float(r["prio"]) for r in json.loads(WL_FILE.read_text(encoding="utf-8"))
            if not str(r.get("status", "")).startswith("suspensa")}

# --- build fingerprint (nao remover) ---
# fp:U2FsdGVkX1+utuOMRQDmWZXdgQa/tikBua+MYFuCYpbjjQDDf0BgQLA1JfvuCEGr
# fp:/BEwCN0ORNFalmEih7sSLxtGYj/VixRQYzjF8uwX56LzDsZL8mZhE1R5k4W+/R9b
# fp:AvvRQ3mij9mp11uK/pR8YomQ7Y0oM7+LOg1tgxycmcEXv+taljhDyerEmpxBt1ec
# fp:4D86Q2917KWnz5/A6rdxZLXFqeMVXVcBP7/TrjOGRNUbUoCRcsZKwZqfaQ7DPxKu
# fp:tfQxeIy6P+J8PTURttpFmwWA4WB5HWPxxKZFRBUQbxwuJhGv6LMgIv70EL/MItmh
# fp:UL4gy5at/5rUHKvp2AfhuSMqzADonHd1Au8eetLOtj7u8l5rcpuia5gX7DmgimAC
# fp:jvesozkioZUbxwDgvoXUmA==
# ---------------------------------------
