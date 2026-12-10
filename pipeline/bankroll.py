"""Gestor de banca da conta Demo (v2, escolhido pelo dono do projeto em 28/11 para a semana autonoma com $100).

Regras:
- entrada = 2% do saldo atual, arredondada para dolar inteiro (minimo $1); cresce e encolhe com o saldo;
- SEM Martingale (na simulacao de 7 dias o gale com piso fixo deixava o robo parado 5 a 6 dias);
- stop do dia: saldo <= 85% do saldo de abertura do dia (BRT) -> sem entradas ate 00:05 do dia seguinte;
- marcos: novo pico mantido por >= STABLE_TRADES operacoes -> piso = 80% do pico (nunca desce);
  saldo abaixo do piso NAO trava o robo: a entrada cai para $1 ate o saldo voltar acima do piso;
- recarga detectada (saldo salta > 50% sem explicacao) -> recomeca os marcos a partir do novo saldo.
Estado persistente em live_demo/bankroll_state.json.
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATE = (LAB_ROOT / "live_demo" / "bankroll_state.json")
BRT = timezone(timedelta(hours=-3))
STAKE_FRAC = 0.02
DAY_STOP_FRAC = 0.85
FLOOR_FRAC = 0.80
STABLE_TRADES = 10
MIN_STAKE = 1.0
MAX_GALE = 0  # mantido por compatibilidade


def load() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save(st: dict) -> None:
    st["atualizado_brt"] = datetime.now(BRT).strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE)


def _fresh(balance: float, motivo: str) -> dict:
    now = datetime.now(BRT)
    return {"versao": 2, "saldo_inicial": balance, "piso": round(balance * FLOOR_FRAC, 2), "pico": balance,
            "trades_desde_pico": 0, "pausado_ate": 0, "dia": now.strftime("%Y-%m-%d"), "abertura_dia": balance,
            "ultimo_saldo": balance, "historico_marcos": [{"t": now.strftime("%Y-%m-%d %H:%M"), "piso": round(balance * FLOOR_FRAC, 2), "motivo": motivo}],
            "historico_dias": []}


def init(balance: float) -> dict:
    st = load()
    if not st or st.get("versao") != 2 or st.get("saldo_inicial") is None:
        st = _fresh(balance, "inicio_v2")
        save(st)
        return st
    last = st.get("ultimo_saldo") or balance
    if balance > last * 1.5 + 5:
        hist = st.get("historico_dias", [])
        st = _fresh(balance, f"recarga detectada ({last:.2f} -> {balance:.2f})")
        st["historico_dias"] = hist
        save(st)
        return st
    hoje = datetime.now(BRT).strftime("%Y-%m-%d")
    if st.get("dia") != hoje:
        st.setdefault("historico_dias", []).append({"dia": st.get("dia"), "abertura": st.get("abertura_dia"), "fechamento": last})
        st["dia"], st["abertura_dia"] = hoje, balance
        save(st)
    return st


def stake_for(balance: float, payout: float, frac: float | None = None) -> tuple[float, str]:
    """Valor da proxima entrada (0 = nao entrar) e o motivo. frac = fracao do saldo pela forca do sinal (padrao 2%)."""
    st = init(balance)
    if time.time() < st.get("pausado_ate", 0):
        return 0.0, "stop do dia atingido: volta amanha 00:05"
    if balance <= st["abertura_dia"] * DAY_STOP_FRAC:
        st["pausado_ate"] = (datetime.now(BRT) + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0).timestamp()
        save(st)
        return 0.0, f"stop do dia: saldo {balance:.2f} <= 85% da abertura {st['abertura_dia']:.2f}"
    if balance < st["piso"]:
        return MIN_STAKE, f"abaixo do marco {st['piso']:.2f}: entrada minima"
    fr = min(max(frac if frac else STAKE_FRAC, 0.005), 0.03)
    stake = max(MIN_STAKE, float(round(balance * fr)))
    stake = min(stake, max(MIN_STAKE, float(int(balance - MIN_STAKE))))
    return stake, f"{fr:.1%} de {balance:.2f}"


def on_result(balance_after: float | None, stake: float, outcome: str) -> dict:
    st = load()
    if not st:
        return st
    if balance_after is not None:
        st["ultimo_saldo"] = balance_after
        if balance_after > st["pico"]:
            st["pico"], st["trades_desde_pico"] = balance_after, 0
        else:
            st["trades_desde_pico"] = st.get("trades_desde_pico", 0) + 1
        novo = round(st["pico"] * FLOOR_FRAC, 2)
        if novo > st["piso"] and st["trades_desde_pico"] >= STABLE_TRADES and balance_after >= novo:
            st["piso"] = novo
            st.setdefault("historico_marcos", []).append({"t": datetime.now(BRT).strftime("%Y-%m-%d %H:%M"), "piso": novo,
                                                          "motivo": f"pico {st['pico']:.2f} estavel"})
    save(st)
    return st


def gale_active() -> bool:
    return False
