"""Storico orario di TVL e APY delle reserve Kamino Lend.

Uso:
    pip install requests pandas
    python kamino_history.py RESERVE_ID [RESERVE_ID ...] --days 90
"""
import argparse
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://api.kamino.finance"
ENV = "mainnet-beta"
OUT_DIR = Path("historicalData")
CHUNK_DAYS = 30  # finestre piccole per evitare risposte troppo grandi

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


def get(path, **params):
    r = session.get(f"{API}{path}", params={"env": ENV, **params}, timeout=60)
    r.raise_for_status()
    return r.json()


def find_markets(reserve_ids):
    """Mappa ogni reserve al suo market (l'endpoint storico li vuole entrambi)."""
    missing, found = set(reserve_ids), {}
    markets = sorted(get("/v2/kamino-market"), key=lambda m: not m.get("isPrimary"))
    for market in markets:
        if not missing:
            break
        pubkey = market["lendingMarket"]
        for res in get(f"/kamino-market/{pubkey}/reserves/metrics"):
            if res["reserve"] in missing:
                found[res["reserve"]] = pubkey
                missing.remove(res["reserve"])
    if missing:
        raise SystemExit(f"Reserve non trovate in nessun market: {', '.join(missing)}")
    return found


def parse(payload):
    """Accetta sia {'history': [{timestamp, metrics}]} sia una lista piatta."""
    rows = payload.get("history", []) if isinstance(payload, dict) else payload
    return [{"timestamp": r["timestamp"], **r.get("metrics", r)} for r in rows]


def pick(df, *names):
    """Prima colonna disponibile tra i nomi possibili, convertita in numero."""
    for name in names:
        if name in df:
            return pd.to_numeric(df[name], errors="coerce")
    raise KeyError(f"Nessuna di {names} nella risposta. Colonne: {list(df.columns)}")


def fetch_history(market, reserve, start, end):
    rows, cursor = [], start
    while cursor < end:
        nxt = min(cursor + pd.Timedelta(days=CHUNK_DAYS), end)
        rows += parse(get(
            f"/kamino-market/{market}/reserves/{reserve}/metrics/history",
            start=cursor.isoformat(), end=nxt.isoformat(), frequency="hour"))
        cursor = nxt
    if not rows:
        return pd.DataFrame()

    raw = pd.DataFrame(rows)
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(raw["timestamp"], utc=True, format="ISO8601"),
        "symbol": raw["symbol"] if "symbol" in raw else raw.get("liquidityToken"),
        "deposited": pick(raw, "totalSupply"),
        "borrowed": pick(raw, "totalBorrows", "totalBorrow"),
        "deposited_usd": pick(raw, "depositTvl", "totalSupplyUsd"),
        "borrowed_usd": pick(raw, "borrowTvl", "totalBorrowUsd"),
        "supply_apy": pick(raw, "supplyInterestAPY", "supplyApy"),
        "borrow_apy": pick(raw, "borrowInterestAPY", "borrowApy"),
    })
    df["tvl_usd"] = df["deposited_usd"] - df["borrowed_usd"]
    df["utilization"] = df["borrowed"] / df["deposited"].where(df["deposited"] > 0)
    return (df.drop_duplicates("timestamp")
              .sort_values("timestamp")
              .set_index("timestamp"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reserves", nargs="+", help="uno o più reserve ID")
    ap.add_argument("--days", type=int, default=30, help="giorni di storico (default 30)")
    args = ap.parse_args()

    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=args.days)
    OUT_DIR.mkdir(exist_ok=True)

    for reserve, market in find_markets(args.reserves).items():
        df = fetch_history(market, reserve, start, end)
        if df.empty:
            print(f"{reserve}: nessun dato nel periodo")
            continue
        path = OUT_DIR / f"{df['symbol'].iloc[-1]}_{reserve}.csv"
        df.to_csv(path)
        print(f"{path}: {len(df)} righe, {df.index[0]} -> {df.index[-1]}")


if __name__ == "__main__":
    main()
