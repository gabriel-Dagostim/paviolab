"""Monitor de onda de mercado: imprensa publica multi-pais, calendario economico, anuncios de exchange e baleias.

Somente fontes PUBLICAS e gratuitas, cada uma consultada dentro do proprio limite (sem rodizio de contas/chaves):
- RSS de veiculos (CoinDesk, Cointelegraph, The Block, Decrypt, Investing, FXStreet, BBC, Fed, SEC) a cada 60 s;
- Google News RSS em varios idiomas/paises (agrega milhares de veiculos) a cada 120 s;
- GDELT DOC 2.0 (imprensa mundial, 65 idiomas) a cada 90 s, alternando consultas;
- Anuncios da Binance (listagens/deslistagens) a cada 30 s;
- Calendario economico ForexFactory (semana) a cada 1 h;
- Baleias: BTC na mempool (>= 100 BTC) a cada 10 s; ETH >= US$ 10 mi (Blockchair) a cada 120 s.

Confirmacao: um tema (ativo + assunto) vira "confirmado" quando >= 3 veiculos DISTINTOS o publicam em 30 min.
Saidas: data/history_max/news/{headlines,whales}_<data>.jsonl, calendar.json e live_demo/news_state.json (estado atual).
"""
from __future__ import annotations
import os as _os
from pathlib import Path as _P
LAB_ROOT = _P(_os.environ.get("LAB_ROOT", _P(__file__).resolve().parents[1]))  # raiz do projeto

import hashlib
import json
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = LAB_ROOT
OUT = ROOT / "data" / "history_max" / "news"
OUT.mkdir(parents=True, exist_ok=True)
STATE = ROOT / "live_demo" / "news_state.json"
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (market-research-bot)"
LOCK = threading.Lock()

RSS = {
    "coindesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "cointelegraph": "https://cointelegraph.com/rss",
    "theblock": "https://www.theblock.co/rss.xml",
    "decrypt": "https://decrypt.co/feed",
    "investing": "https://www.investing.com/rss/news_301.rss",
    "fxstreet": "https://www.fxstreet.com/rss/news",
    "bbc_business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "fed": "https://www.federalreserve.gov/feeds/press_all.xml",
    "sec": "https://www.sec.gov/news/pressreleases.rss",
}
GNEWS = [  # (consulta, hl, gl, ceid)
    ("bitcoin OR ethereum OR crypto when:1h", "en-US", "US", "US:en"),
    ("bitcoin OR ethereum OR cripto when:1h", "pt-BR", "BR", "BR:pt-419"),
    ("bitcoin OR ethereum OR cripto when:1h", "es-419", "MX", "MX:es-419"),
    ("bitcoin OR ethereum when:1h", "ja", "JP", "JP:ja"),
    ("bitcoin OR ethereum OR krypto when:1h", "de", "DE", "DE:de"),
    ("bitcoin OR ethereum when:1h", "ko", "KR", "KR:ko"),
    ("Fed OR inflation OR CPI OR tariff when:1h", "en-US", "US", "US:en"),
]
GDELT_Q = ["(bitcoin OR ethereum OR cryptocurrency)", "(\"federal reserve\" OR inflation OR tariff OR recession)",
           "(solana OR XRP OR ripple OR binance)"]

TOPICS = {
    "BTC": r"\bbitcoin|\bbtc\b", "ETH": r"\bethereum|\beth\b|ether\b", "SOL": r"\bsolana|\bsol\b", "XRP": r"\bxrp\b|ripple",
    "MACRO": r"\bfed\b|federal reserve|fomc|inflation|\bcpi\b|payroll|tariff|rate (cut|hike)|powell|recession",
}
SUBJECTS = {
    "hack": r"hack|exploit|stolen|drain|breach", "etf": r"\betf\b", "regulacao": r"\bsec\b|lawsuit|\bban(s|ned)?\b|regulat|court|ruling",
    "listagem": r"\blist(s|ing|ed)?\b|delist", "liquidacao": r"liquidat", "alta": r"surge|soar|rall|jump|record high|all-time high",
    "queda": r"crash|plunge|tumble|slump|sell-?off|\bdump|\bfall(s|ing)?\b|\bdrops?\b", "juros": r"rate (cut|hike)|fomc|powell|interest rate",
    "compra_institucional": r"saylor|microstrategy|\bstrategy\b.*(buy|purchas|acquir)|etf (inflow|entrada)|treasury (buy|purchas)|(buys|bought|purchases?|acquires?) [0-9,.]+ (btc|bitcoin|eth)",
}
SEEN: set[str] = set()
RECENT: deque = deque(maxlen=5000)  # (ts, fonte_dominio, topicos, assuntos, titulo)
WHALES: deque = deque(maxlen=2000)
CAL: list = []


def now() -> datetime:
    return datetime.now(timezone.utc)


def append(kind: str, row: dict) -> None:
    with LOCK:
        with (OUT / f"{kind}_{now():%Y-%m-%d}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def classify(title: str) -> tuple[list, list]:
    t = title.lower()
    return [k for k, rx in TOPICS.items() if re.search(rx, t)], [k for k, rx in SUBJECTS.items() if re.search(rx, t)]


def add_headline(src: str, title: str, link: str, published: datetime | None, domain: str | None = None) -> None:
    title = re.sub(r"\s+", " ", title or "").strip()
    if not title:
        return
    key = hashlib.md5(title.lower()[:120].encode()).hexdigest()
    if key in SEEN:
        return
    SEEN.add(key)
    tops, subs = classify(title)
    dom = domain or urlparse(link or "").netloc.replace("www.", "") or src
    row = {"seen": now().isoformat(), "published": published.isoformat() if published else None, "source": src,
           "domain": dom, "title": title, "link": link, "topics": tops, "subjects": subs}
    t_ev = published if published and published <= now() else now()  # hora real da publicacao (acervo antigo nao conta)
    RECENT.append((t_ev, dom, tops, subs, title))
    append("headlines", row)


def parse_rss(src: str, xml: bytes, domain_from_source: bool = False) -> None:
    root = ET.fromstring(xml)
    for it in root.iter("item"):
        title = it.findtext("title") or ""
        link = it.findtext("link") or ""
        pub = None
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate")).astimezone(timezone.utc)
        except Exception:
            pass
        dom = None
        if domain_from_source:  # Google News: o veiculo real esta em <source url=...>
            s_el = it.find("source")
            if s_el is not None:
                dom = urlparse(s_el.get("url", "")).netloc.replace("www.", "") or s_el.text
                title = re.sub(r"\s+-\s+[^-]+$", "", title)
        add_headline(src, title, link, pub, dom)


def loop(fn, every: float) -> None:
    while True:
        t = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            append("errors", {"t": now().isoformat(), "fn": fn.__name__, "err": repr(e)[:300]})
        time.sleep(max(1.0, every - (time.time() - t)))


def poll_rss() -> None:
    for src, url in RSS.items():
        try:
            r = S.get(url, timeout=15)
            if r.status_code == 200:
                parse_rss(src, r.content)
        except Exception:
            pass
        time.sleep(0.5)


def poll_gnews() -> None:
    for q, hl, gl, ceid in GNEWS:
        r = S.get("https://news.google.com/rss/search", params={"q": q, "hl": hl, "gl": gl, "ceid": ceid}, timeout=15)
        if r.status_code == 200:
            parse_rss(f"gnews_{gl}", r.content, domain_from_source=True)
        time.sleep(2)


_gi = [0]


def poll_gdelt() -> None:
    q = GDELT_Q[_gi[0] % len(GDELT_Q)]
    _gi[0] += 1
    r = S.get("https://api.gdeltproject.org/api/v2/doc/doc",
              params={"query": q, "mode": "artlist", "maxrecords": 75, "format": "json", "timespan": "30min", "sort": "datedesc"}, timeout=20)
    if r.status_code != 200:
        return
    for a in r.json().get("articles", []):
        pub = None
        try:
            pub = datetime.strptime(a.get("seendate", ""), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except Exception:
            pass
        add_headline(f"gdelt_{a.get('sourcecountry', '')}", a.get("title", ""), a.get("url", ""), pub, a.get("domain"))


def poll_binance() -> None:
    for typ in (1,):
        r = S.get("https://www.binance.com/bapi/composite/v1/public/cms/article/list/query",
                  params={"type": typ, "pageNo": 1, "pageSize": 10}, timeout=15).json()
        for cat in r.get("data", {}).get("catalogs", []):
            for a in cat.get("articles", []):
                add_headline("binance_" + str(cat.get("catalogName", ""))[:20], a.get("title", ""),
                             f"https://www.binance.com/en/support/announcement/{a.get('code', '')}",
                             datetime.fromtimestamp(a.get("releaseDate", 0) / 1000, tz=timezone.utc), "binance.com")


def poll_calendar() -> None:
    global CAL
    r = S.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=15)
    try:
        ev = r.json()
    except ValueError:  # limite do feed: usa a ultima copia salva
        f = OUT / "calendar.json"
        CAL = [e for e in json.loads(f.read_text(encoding="utf-8")) if e.get("impact") in ("High", "Medium")] if f.exists() else CAL
        return
    CAL = [e for e in ev if e.get("impact") in ("High", "Medium")]
    (OUT / "calendar.json").write_text(json.dumps(ev, ensure_ascii=False, indent=0), encoding="utf-8")


_btc_seen: set = set()


def poll_btc_whales() -> None:
    for tx in S.get("https://mempool.space/api/mempool/recent", timeout=10).json():
        btc = tx.get("value", 0) / 1e8
        if btc >= 100 and tx["txid"] not in _btc_seen:
            _btc_seen.add(tx["txid"])
            row = {"t": now().isoformat(), "chain": "BTC", "amount": btc, "txid": tx["txid"]}
            WHALES.append((now(), "BTC", btc))
            append("whales", row)


_eth_seen: set = set()


def poll_eth_whales() -> None:
    j = S.get("https://api.blockchair.com/ethereum/transactions", params={"q": "value_usd(10000000..)", "limit": 10, "s": "id(desc)"},
              timeout=20).json()
    for tx in j.get("data", []) or []:
        h = tx.get("hash")
        if h and h not in _eth_seen:
            _eth_seen.add(h)
            row = {"t": now().isoformat(), "chain": "ETH", "usd": tx.get("value_usd"), "time": tx.get("time"),
                   "from": tx.get("sender"), "to": tx.get("recipient"), "hash": h}
            WHALES.append((now(), "ETH", tx.get("value_usd")))
            append("whales", row)


TG_CHANNELS = ["whale_alert_io", "cointelegraph", "wublockchainenglish", "binance_announcements", "treenewsfeed"]
TG_SEEN: set = set()
EXCH = r"binance|coinbase|kraken|okx|okex|bybit|bitfinex|huobi|htx|kucoin|gemini|bitstamp|upbit|bithumb|gate\.io|bitget"
TG_FLOW: deque = deque(maxlen=2000)  # (ts, ativo, usd, sentido: +1 entrada em exchange / -1 saida / 0 outro)


def _tg_text(html: str) -> str:
    import html as _h
    return _h.unescape(re.sub(r"<[^>]+>", " ", html)).strip()


def poll_telegram() -> None:
    """Paginas publicas t.me/s/<canal> (sem login): noticias rapidas e alertas de baleia (Whale Alert, gratis)."""
    for ch in TG_CHANNELS:
        try:
            r = S.get(f"https://t.me/s/{ch}", timeout=12)
            if r.status_code != 200:
                continue
            for post, body, ts in re.findall(r'data-post="([^"]+)".*?tgme_widget_message_text[^>]*>(.*?)</div>.*?<time datetime="([^"]+)"', r.text, flags=re.S):
                if post in TG_SEEN:
                    continue
                TG_SEEN.add(post)
                txt = _tg_text(body)
                pub = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
                if ch == "whale_alert_io":
                    m = re.search(r"([\d,\.]+)\s*[#$]?(BTC|ETH|USDT|USDC|XRP|SOL)\b.*?\(([\d,\.]+)\s*USD\).*?from\s+(.*?)\s+to\s+(.*?)$", txt, flags=re.I | re.S)
                    if m:
                        frm, to = m.group(4).lower(), m.group(5).lower()
                        sent = 1 if re.search(EXCH, to) and not re.search(EXCH, frm) else (-1 if re.search(EXCH, frm) and not re.search(EXCH, to) else 0)
                        usd = float(m.group(3).replace(",", ""))
                        TG_FLOW.append((pub, m.group(2).upper(), usd, sent))
                        append("whales", {"t": now().isoformat(), "pub": pub.isoformat(), "chain": m.group(2).upper(), "usd": usd,
                                          "sentido_exchange": sent, "fonte": "whale_alert_tg", "texto": txt[:200]})
                    continue
                add_headline(f"tg_{ch}", txt[:300], f"https://t.me/{post}", pub, f"t.me/{ch}")
        except Exception:
            pass
        time.sleep(1)


def state() -> dict:
    t = now()
    win = [r for r in list(RECENT) if (t - r[0]).total_seconds() <= 1800]
    clusters: dict = {}
    for ts, dom, tops, subs, title in win:
        for tp in tops or ["GERAL"]:
            for sb in subs or ["geral"]:
                c = clusters.setdefault(f"{tp}|{sb}", {"domains": set(), "n": 0, "last": ts, "ex": title})
                c["domains"].add(dom)
                c["n"] += 1
                if ts > c["last"]:
                    c["last"], c["ex"] = ts, title
    conf = {k: {"veiculos": len(v["domains"]), "manchetes": v["n"], "ultima": v["last"].isoformat(), "exemplo": v["ex"]}
            for k, v in clusters.items() if len(v["domains"]) >= 3 and not k.endswith("|geral")}
    upcoming = []
    for e in CAL:
        try:
            dt = datetime.fromisoformat(e["date"]).astimezone(timezone.utc)
        except Exception:
            continue
        mins = (dt - t).total_seconds() / 60
        if -30 <= mins <= 120:
            upcoming.append({"titulo": e["title"], "pais": e["country"], "impacto": e["impact"], "minutos": round(mins, 1)})
    wh = [w for w in list(WHALES) if (t - w[0]).total_seconds() <= 900]
    return {"atualizado": t.isoformat(), "manchetes_30min": len(win), "temas_confirmados": conf,
            "calendario_proximo": sorted(upcoming, key=lambda x: x["minutos"]),
            "baleias_15min": {"BTC_n": sum(1 for w in wh if w[1] == "BTC"), "BTC_total": round(sum(w[2] for w in wh if w[1] == "BTC"), 1),
                              "ETH_n": sum(1 for w in wh if w[1] == "ETH")},
            "fluxo_exchanges_30min": {a: {"entrada_usd": round(sum(x[2] for x in list(TG_FLOW) if x[1] == a and x[3] == 1 and (t - x[0]).total_seconds() <= 1800)),
                                          "saida_usd": round(sum(x[2] for x in list(TG_FLOW) if x[1] == a and x[3] == -1 and (t - x[0]).total_seconds() <= 1800))}
                                      for a in ("BTC", "ETH", "USDT", "USDC")}}


def write_state() -> None:
    st = state()
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE)


if __name__ == "__main__":
    try:
        poll_calendar()
    except Exception:
        pass
    for fn, ev in ((poll_rss, 60), (poll_gnews, 120), (poll_gdelt, 90), (poll_binance, 30), (poll_calendar, 900),
                   (poll_btc_whales, 10), (poll_eth_whales, 120), (poll_telegram, 30), (write_state, 15)):
        threading.Thread(target=loop, args=(fn, ev), daemon=True).start()
    print(f"[news] iniciado {now():%H:%M:%S}", flush=True)
    while True:
        time.sleep(60)
