"""Eventi di illiquidità delle reserve: probabilità, grafici e riepilogo.

Evento: nelle successive --ore la liquidità disponibile scende a --quota volte
l'allocazione o meno (cioè viene prelevato almeno 1 - quota del deposito).

Uso: python3 events.py [cartella_o_csv] [--ore 26] [--quota 0.25]
                       [--allocazioni 100000 500000 ...] [--out risultati]
Con un singolo CSV stampa anche le statistiche di dettaglio della reserve.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = 26                   # orizzonte dell'evento in ore (default)
QUOTA = 0.25             # evento: disponibile <= QUOTA * allocazione
MIN_DEPOSITED = 10_000   # esclude la fase di bootstrap
P_MINIMA = 0.02          # floor per le reserve con poco storico
GIORNI_MINIMI = 90       # sotto questa durata si applica il floor


def carica(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    df = df.asfreq("h")                  # le ore mancanti diventano NaN
    df["L"] = df["deposited"] - df["borrowed"]
    return df


def min_futuro(s, h=H):
    """Minimo di s su t+1 ... t+h; NaN se la finestra è incompleta."""
    return s[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)


def prepara(path, ore=H):
    """Carica un CSV, taglia la fase di bootstrap e calcola L_min e calo."""
    df = carica(path)
    attivo = df["deposited"] >= MIN_DEPOSITED
    if not attivo.any():
        raise ValueError(f"mai sopra {MIN_DEPOSITED:,} depositati")
    df = df.loc[attivo.idxmax():].copy()
    df["L_min"] = min_futuro(df["L"], ore)
    df["calo"] = (1 - df["L_min"] / df["L"].where(df["L"] > 0)).clip(0, 1)
    if df["calo"].notna().sum() == 0:
        raise ValueError(f"nessuna finestra di {ore}h completa")
    return df


def prob_evento(df, x, quota=QUOTA):
    """P(nell'orizzonte la liquidità disponibile scende a quota * x o meno).
    Il calo % storico viene applicato a (L attuale + nostro deposito x).
    """
    v = df.dropna(subset=["L", "L_min"])
    v = v[v["L"] > 0]
    calo = (1 - v["L_min"] / v["L"]).clip(0, 1)
    L_now = df["L"].dropna().iloc[-1]
    soglia = (L_now + (1 - quota) * x) / (L_now + x)
    return soglia, (calo >= soglia - 1e-12).mean()


def leggi_reserve(path, ore=H):
    """Dati compatti di una reserve per il modello di allocazione."""
    df = prepara(path, ore)
    v = df.dropna(subset=["L", "L_min"])
    L = v["L"].to_numpy()
    calo = np.ones(len(v))                      # L <= 0: caso peggiore
    pos = L > 0
    calo[pos] = np.clip(1 - v["L_min"].to_numpy()[pos] / L[pos], 0, 1)
    return {"nome": path.stem,
            "simbolo": df["symbol"].iloc[-1],
            "apy": df["supply_apy"].dropna().iloc[-6:].mean(),  # media ultime 6h
            "L": max(df["L"].dropna().iloc[-1], 0),
            "calo": np.sort(calo),
            "giorni": len(v) / 24}


def prob(r, x, quota=QUOTA):
    """P(disponibile <= quota*x nell'orizzonte) per un deposito x > 0."""
    soglia = (r["L"] + (1 - quota) * x) / (r["L"] + x)
    n = len(r["calo"])
    p = (n - np.searchsorted(r["calo"], soglia, side="right")) / n
    return max(p, P_MINIMA) if r["giorni"] < GIORNI_MINIMI else p


def grafico(df, nome, probs, ore, quota, out):
    fig, ax = plt.subplots(5, 1, figsize=(12, 17))
    for a in ax[1:4]:
        a.sharex(ax[0])

    ax[0].plot(df["deposited"], label="deposited")
    ax[0].plot(df["borrowed"], label="borrowed")
    ax[0].set_title(f"{nome}: depositi e prestiti (token)")
    ax[0].legend()

    ax[1].plot(df["L"], color="tab:green")
    ax[1].axhline(0, color="black", lw=.8)
    ax[1].set_title("Liquidità L = deposited - borrowed (token)")

    ax[2].plot(df["supply_apy"] * 100, color="tab:purple")
    ax[2].set_title("Supply APY (%)")

    ax[3].plot(df["calo"] * 100, color="tab:red")
    ax[3].set_title(f"Calo massimo di L nelle successive {ore}h (%)")

    ax[4].plot([f"{x:,.0f}" for x in probs], [p * 100 for p in probs.values()],
               marker="o")
    ax[4].set_title(f"P(disponibile <= {quota:.0%} dell'allocazione in {ore}h) "
                    "in funzione dell'allocazione (%)")
    ax[4].set_ylim(bottom=0)

    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / f"{nome}.png", dpi=110)
    plt.close(fig)


def dettagli(df, allocazioni, ore, quota):
    print(f"Periodo: {df.index[0]} -> {df.index[-1]} ({len(df) / 24:.1f} giorni)")
    print(f"Ore mancanti: {df['L'].isna().sum()}")

    print("\nLiquidità L (token):")
    print(df["L"].quantile([0, .01, .05, .25, .5, .75, 1]).round(0).to_string())
    print(f"Ore con L <= 0: {(df['L'] <= 0).sum()}")

    deflusso = (df["L"] - df["L_min"]).clip(lower=0)
    validi = df.dropna(subset=["L", "L_min"])
    print(f"\nDeflusso massimo nelle {ore}h (token):")
    print(deflusso[validi.index].quantile([.5, .9, .95, .99, 1]).round(0).to_string())

    print(f"\nEvento: prelevato almeno il {1 - quota:.0%} del deposito in {ore}h:")
    for x in allocazioni:
        soglia, p = prob_evento(df, x, quota)
        print(f"x={x:>12,.0f}  calo critico={soglia:.1%}  P={p:.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("percorso", nargs="?", default="historicalData",
                    help="cartella di CSV oppure un singolo CSV")
    ap.add_argument("--ore", type=int, default=H,
                    help=f"orizzonte T dell'evento in ore (default {H})")
    ap.add_argument("--quota", type=float, default=QUOTA,
                    help=f"evento: disponibile <= quota*allocazione (default {QUOTA})")
    ap.add_argument("--allocazioni", type=float, nargs="+",
                    default=[100_000, 500_000, 1_000_000, 5_000_000])
    ap.add_argument("--out", default="risultati")
    a = ap.parse_args()
    if a.ore < 1 or not 0 < a.quota < 1:
        ap.error("servono ore >= 1 e 0 < quota < 1")

    p = Path(a.percorso)
    files = [p] if p.is_file() else sorted(p.glob("*.csv"))
    if not files:
        sys.exit(f"Nessun CSV in '{p}'")
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    righe = []
    for f in files:
        try:
            df = prepara(f, a.ore)
            probs = {x: prob_evento(df, x, a.quota)[1] for x in a.allocazioni}
            grafico(df, f.stem, probs, a.ore, a.quota, out)
        except Exception as e:           # un CSV rotto non ferma gli altri
            print(f"SALTATO {f.name}: {e}")
            continue
        if p.is_file():
            dettagli(df, a.allocazioni, a.ore, a.quota)
        righe.append({"reserve": f.stem,
                      "giorni": round(len(df) / 24, 1),
                      "ore_mancanti": int(df["L"].isna().sum()),
                      "L_attuale": round(df["L"].dropna().iloc[-1]),
                      "apy_attuale": df["supply_apy"].dropna().iloc[-1],
                      **{f"P_{x:,.0f}": pr for x, pr in probs.items()}})

    if righe:
        tab = pd.DataFrame(righe)
        tab.to_csv(out / "riepilogo.csv", index=False)
        print(f"\nEvento: prelevato almeno il {1 - a.quota:.0%} in {a.ore}h")
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
