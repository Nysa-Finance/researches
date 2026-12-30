"""Backtest walk-forward come backtest.py, ma con vincolo di liquidità
all'esecuzione: il modello decide i pesi come sempre; se al momento del
deposito una reserve non ha almeno --mult volte (default x1) l'importo
pianificato, riceve al massimo liquidità/mult e l'eccesso scende alla
reserve immediatamente sotto nella graduatoria dell'allocazione (che a sua
volta rispetta cap e liquidità), a cascata. Ciò che nessuna reserve può
assorbire resta cash.

Uso: python3 backtest_caps.py                 (default: --lam 0.13 --cap 20)
     python3 backtest_caps.py --lam 0.13 0.5 --cap 20 25 --mult 2
Richiede events.py, model.py e backtest.py. Output in risultati_backtest_caps/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import events
from backtest import H, carica_tutto, stato
from model import INVESTITO, risolvi

OUT = Path("risultati_backtest_caps")


def esegui(piano, score, lim):
    """Deposita gli importi pianificati rispettando i limiti di liquidità.
    L'eccesso di una reserve scende alla successiva in graduatoria
    (peso pianificato decrescente, a parità di peso punteggio migliore)."""
    ordine = np.lexsort((-score, -piano))
    x = np.zeros(len(piano))
    eccesso = 0.0
    for i in ordine:
        desiderato = piano[i] + eccesso
        x[i] = min(desiderato, lim[i])
        eccesso = desiderato - x[i]
    return x, eccesso


def simula(indice, reserve, capitale, lam, cap, warmup, ore, quota, mult):
    valore, t0 = capitale, None
    ore_out, giorni, pesi = [], [], []
    for t in range(0, len(indice) - H, H):
        validi = [(r, s) for r in reserve
                  if (s := stato(r, t, capitale, warmup, ore, quota)) is not None]
        if len(validi) * cap < INVESTITO:
            if t0 is not None:
                print(f"ATTENZIONE cap {cap}%: backtest chiuso il {indice[t]}, "
                      f"reserve con dati: {len(validi)}, ne servono "
                      f"{-(-INVESTITO // cap)}")
                for r in sorted(reserve, key=lambda r: r["fine"]):
                    print(f"  {r['nome'][:30]}  {r['inizio']:%Y-%m-%d %H:%M}"
                          f" -> {r['fine']:%Y-%m-%d %H:%M}")
                break
            continue
        t0 = t if t0 is None else t0
        apy_est = np.array([s[0] for _, s in validi])
        P = np.array([s[1] for _, s in validi])
        sol = risolvi(apy_est, P, lam, cap)

        L0s = np.array([max(r["L"][t], 0) for r, _ in validi])
        lim = np.minimum(cap / 100 * valore, L0s / mult)
        piano = sol["w"] / 100 * valore
        x, in_cash = esegui(piano, apy_est - lam * P[:, 1], lim)

        cash = valore - x.sum()
        w_eff = x / valore * 100
        k = np.minimum(np.rint(w_eff).astype(int), INVESTITO)
        rischio_prev = float((P[np.arange(len(k)), k] * w_eff / 100).sum())

        disp = np.zeros((2, H))                 # [proporzionale, prudente]
        disp += cash
        interessi, evento = 0.0, 0.0
        for (r, _), xi, L0, wi in zip(validi, x, L0s, w_eff):
            if xi <= 0:
                continue
            L = pd.Series(r["L"][t:t + H + 1]).ffill().clip(lower=0).to_numpy()[1:]
            prop = np.minimum(xi, (L0 + xi) * L / L0 if L0 > 0 else L)
            disp[0] += prop
            disp[1] += np.minimum(xi, L)
            apy = pd.Series(r["apy"][t:t + H]).ffill().to_numpy()
            interessi += xi * (np.prod((1 + apy) ** (1 / 8760)) - 1)
            evento += wi / 100 * (prop.min() < quota * xi)
            pesi.append({"data": indice[t], "reserve": r["nome"],
                         "peso_%": round(wi, 2)})

        for h in range(H):
            ore_out.append({"data": indice[t + h + 1],
                            "prelevabile_%": disp[0, h] / valore * 100,
                            "prudente_%": disp[1, h] / valore * 100})
        giorni.append({"data": indice[t], "valore": valore + interessi,
                       "investito_%": x.sum() / valore * 100,
                       "non_piazzato_%": in_cash / valore * 100,
                       "rischio_previsto_%": rischio_prev * 100,
                       "rischio_osservato_%": evento * 100})
        valore += interessi

    if not giorni:
        raise SystemExit("backtest vuoto: riduci --warmup o aumenta --cap")
    ore_out, giorni = pd.DataFrame(ore_out), pd.DataFrame(giorni)
    n = len(giorni)
    peggiore = ore_out.loc[ore_out["prelevabile_%"].idxmin()]
    ris = {"lambda": lam, "cap_%": cap, "mult": mult, "giorni": n,
           "inizio": str(indice[t0].date()),
           "APY_medio_%": ((valore / capitale) ** (365 / n) - 1) * 100,
           "prelev_media_%": ore_out["prelevabile_%"].mean(),
           "prelev_peggiore_%": peggiore["prelevabile_%"],
           "ora_peggiore": str(peggiore["data"])[:16],
           "investito_medio_%": giorni["investito_%"].mean(),
           "guadagno": valore - capitale,
           "prudente_media_%": ore_out["prudente_%"].mean(),
           "prudente_peggiore_%": ore_out["prudente_%"].min(),
           "rischio_previsto_%": giorni["rischio_previsto_%"].mean(),
           "rischio_osservato_%": giorni["rischio_osservato_%"].mean()}
    return ris, ore_out, giorni, pd.DataFrame(pesi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, nargs="+", default=[0.13])
    ap.add_argument("--cap", type=int, nargs="+", default=[20], help="in %%")
    ap.add_argument("--mult", type=float, default=1.0,
                    help="la reserve deve avere almeno mult volte il deposito")
    ap.add_argument("--capitale", type=float, default=300_000)
    ap.add_argument("--cartella", default="historicalData")
    ap.add_argument("--ore", type=int, default=events.H,
                    help=f"orizzonte T dell'evento in ore (default {events.H})")
    ap.add_argument("--quota", type=float, default=events.QUOTA,
                    help="evento: disponibile <= quota*allocazione "
                         f"(default {events.QUOTA})")
    ap.add_argument("--warmup", type=int, default=30,
                    help="giorni di storico minimi per usare una reserve")
    a = ap.parse_args()
    if a.capitale <= 0 or min(a.lam) < 0 or a.warmup < 1 or a.mult <= 0 \
            or not all(1 <= c <= 100 for c in a.cap) \
            or a.ore < 1 or not 0 < a.quota < 1:
        ap.error("parametri non validi")

    indice, reserve = carica_tutto(a.cartella, a.ore)
    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    risultati = []
    for lam in a.lam:
        for cap in a.cap:
            ris, ore_out, giorni, pesi = simula(indice, reserve, a.capitale, lam,
                                                cap, a.warmup, a.ore, a.quota,
                                                a.mult)
            risultati.append(ris)
            nome = f"lam{lam:g}_cap{cap}_x{a.mult:g}"
            ore_out.to_csv(OUT / f"liquidita_{nome}.csv", index=False)
            giorni.to_csv(OUT / f"giorni_{nome}.csv", index=False)
            pesi.to_csv(OUT / f"pesi_{nome}.csv", index=False)
            ax[0].plot(giorni["data"], giorni["valore"], label=nome)
            ax[1].plot(ore_out["data"], ore_out["prelevabile_%"], label=nome)

    ax[0].set_title("Valore del portafoglio")
    ax[1].set_title("Capitale prelevabile subito (%, stima proporzionale)")
    ax[1].set_ylim(0, 102)
    for asse in ax:
        asse.grid(alpha=.3)
        asse.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "backtest_caps.png", dpi=120)
    plt.close(fig)

    tab = pd.DataFrame(risultati)
    tab.to_csv(OUT / "riepilogo.csv", index=False)
    testo = "\n".join(f"{k:22s} " + "  ".join(
        f"{v:>18.2f}" if isinstance(v, float) else f"{v!s:>18}" for v in tab[k])
        for k in tab.columns)
    (OUT / "rapporto_backtest_caps.txt").write_text(testo, encoding="utf-8")
    print(testo)

    print()
    for r in risultati:
        print(f"lam={r['lambda']:g} cap={r['cap_%']}% x{r['mult']:g}: "
              f"APY medio {r['APY_medio_%']:.2f}%/anno, "
              f"prelevabile subito in media {r['prelev_media_%']:.1f}%, "
              f"ora peggiore {r['prelev_peggiore_%']:.1f}% ({r['ora_peggiore']})")


if __name__ == "__main__":
    main()
