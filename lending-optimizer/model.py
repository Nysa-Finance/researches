"""Modello unificato: allocazione ottima su una griglia di lambda x deposit cap.

Per ogni combinazione (lambda, cap) risolve:
    max sum w_i*APY_i - lambda * sum w_i * P_i(w_i * capitale)
con sum w_i = 1 - BUFFER e w_i <= cap. APY_i = media del supply APY delle
ultime 6 ore disponibili nel CSV (snapshot corrente smussato).
P_i = probabilità che nelle successive --ore venga prelevato almeno
(1 - quota) dell'allocazione (vedi events.py).

Uso: python3 model.py [--capitale 300000] [--cartella historicalData]
                      [--lam-min 0 --lam-max 2 --lam-step 0.1]
                      [--cap-min 15 --cap-max 35 --cap-step 1]
                      [--ore 26] [--quota 0.25]
Output in risultati_modello/: model.csv (tabella completa con i pesi),
model.png (heatmap APY e rischio) e tabella a video.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from events import H, QUOTA, leggi_reserve, prob

BUFFER = 0.05                       # quota di capitale sempre non allocata
INVESTITO = round((1 - BUFFER) * 100)
OUT = Path("risultati_modello")


def risolvi(apy, P, lam, cap):
    """Ottimo esatto sulla griglia dell'1% (programmazione dinamica).
    apy[i]; P[i,k] = rischio della reserve i con k% del capitale."""
    k = np.arange(min(cap, INVESTITO) + 1)
    best = np.full(INVESTITO + 1, -np.inf)
    best[0] = 0.0
    scelte = []
    for a, p in zip(apy, P):
        f = k / 100 * (a - lam * p[k])
        nuovo = np.empty_like(best)
        scelta = np.empty(INVESTITO + 1, dtype=int)
        for b in range(INVESTITO + 1):
            m = min(b + 1, len(f))
            tot = f[:m] + best[b - k[:m]]
            scelta[b] = np.argmax(tot)
            nuovo[b] = tot[scelta[b]]
        best = nuovo
        scelte.append(scelta)
    b, w = INVESTITO, []
    for scelta in reversed(scelte):
        w.append(int(scelta[b]))
        b -= scelta[b]
    w = np.array(w[::-1])
    return {"w": w, "apy": float(apy @ w) / 100,
            "rischio": float(P[np.arange(len(w)), w] @ w) / 100}


def heatmap(tab, lambdas, caps, a):
    apy = tab.pivot(index="Deposit_Cap", columns="Lambda", values="Avg_APY_%")
    rischio = tab.pivot(index="Deposit_Cap", columns="Lambda", values="Risk_%")
    apy = apy.reindex(index=caps, columns=lambdas)
    rischio = rischio.reindex(index=caps, columns=lambdas)

    larghezza = max(8.0, .45 * len(lambdas) + 2.5)
    altezza = max(3.5, .3 * len(caps) + 1.5)
    fig, ax = plt.subplots(2, 1, figsize=(larghezza, 2 * altezza + 1))
    dati = [(apy, "Blues", "Avg APY (%)"), (rischio, "Oranges", "Risk (%)")]
    for asse, (m, cmap, titolo) in zip(ax, dati):
        im = asse.imshow(m.to_numpy(), aspect="auto", origin="lower", cmap=cmap)
        asse.set_xticks(range(len(lambdas)), [f"{l:g}" for l in lambdas],
                        rotation=45 if len(lambdas) > 15 else 0)
        asse.set_yticks(range(len(caps)), [f"{c}%" for c in caps])
        asse.set(title=titolo, xlabel="lambda", ylabel="deposit cap")
        fig.colorbar(im, ax=asse)
    fig.suptitle(f"capitale={a.capitale:,.0f}  evento: prelievo >= "
                 f"{1 - a.quota:.0%} in {a.ore}h  investito={INVESTITO}%")
    fig.tight_layout()
    fig.savefig(OUT / "model.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capitale", type=float, default=300_000)
    ap.add_argument("--cartella", default="historicalData")
    ap.add_argument("--lam-min", type=float, default=0.0)
    ap.add_argument("--lam-max", type=float, default=2.0)
    ap.add_argument("--lam-step", type=float, default=0.1)
    ap.add_argument("--cap-min", type=int, default=15, help="in %% del capitale")
    ap.add_argument("--cap-max", type=int, default=35, help="in %% del capitale")
    ap.add_argument("--cap-step", type=int, default=1)
    ap.add_argument("--ore", type=int, default=H,
                    help=f"orizzonte T dell'evento in ore (default {H})")
    ap.add_argument("--quota", type=float, default=QUOTA,
                    help=f"evento: disponibile <= quota*allocazione (default {QUOTA})")
    a = ap.parse_args()
    if a.capitale <= 0 or a.lam_min < 0 or a.lam_max < a.lam_min or a.lam_step <= 0:
        ap.error("serve capitale > 0 e 0 <= lam-min <= lam-max con lam-step > 0")
    if not 1 <= a.cap_min <= a.cap_max <= 100 or a.cap_step < 1:
        ap.error("serve 1 <= cap-min <= cap-max <= 100 con cap-step >= 1")
    if a.ore < 1 or not 0 < a.quota < 1:
        ap.error("servono ore >= 1 e 0 < quota < 1")

    reserve = []
    for f in sorted(Path(a.cartella).glob("*.csv")):
        try:
            reserve.append(leggi_reserve(f, a.ore))
        except Exception as e:
            print(f"SALTATO {f.name}: {e}")
    if not reserve:
        ap.error(f"nessuna reserve valida in '{a.cartella}'")
    if len({r["simbolo"] for r in reserve}) > 1:
        ap.error("asset diversi nella cartella: serve un asset alla volta")
    nomi = [r["nome"] for r in reserve]

    apy = np.array([r["apy"] for r in reserve])
    P = np.array([[0.0] + [prob(r, k / 100 * a.capitale, a.quota)
                           for k in range(1, INVESTITO + 1)] for r in reserve])

    lambdas = [round(l, 10) for l in
               np.arange(a.lam_min, a.lam_max + a.lam_step / 2, a.lam_step)]
    caps = list(range(a.cap_min, a.cap_max + 1, a.cap_step))

    righe = []
    for cap in caps:
        if cap * len(reserve) < INVESTITO:
            print(f"cap {cap}%: con {len(reserve)} reserve non si riesce "
                  f"a investire il {INVESTITO}%")
            continue
        for lam in lambdas:
            p = risolvi(apy, P, lam, cap)
            righe.append({"Deposit_Cap": cap, "Lambda": lam,
                          "Avg_APY_%": round(p["apy"] * 100, 4),
                          "Risk_%": round(p["rischio"] * 100, 4),
                          "n_reserve": int((p["w"] > 0).sum()),
                          "peso_max_%": int(p["w"].max()),
                          "pesi": ", ".join(f"{nomi[j][:16]} {p['w'][j]}%"
                                            for j in np.argsort(p["w"])[::-1]
                                            if p["w"][j])})
    if not righe:
        ap.error("nessuna combinazione fattibile: alza cap-max o aggiungi reserve")

    tab = pd.DataFrame(righe)
    OUT.mkdir(exist_ok=True)
    tab.to_csv(OUT / "model.csv", index=False)
    heatmap(tab, lambdas, [c for c in caps if c in set(tab["Deposit_Cap"])], a)

    print(f"\ncapitale={a.capitale:,.0f}  reserve={len(reserve)}  "
          f"combinazioni={len(tab)}  evento: prelievo >= {1 - a.quota:.0%} "
          f"in {a.ore}h")
    print(tab[["Deposit_Cap", "Lambda", "Avg_APY_%", "Risk_%"]]
          .to_string(index=False))
    migliore = tab.sort_values(["Avg_APY_%", "Risk_%"],
                               ascending=[False, True]).iloc[0]
    print(f"\nMiglior APY: {migliore['Avg_APY_%']:.2f}% "
          f"(rischio {migliore['Risk_%']:.2f}%) con cap="
          f"{migliore['Deposit_Cap']}% lambda={migliore['Lambda']:g}")
    print(f"Pesi: {migliore['pesi']}")


if __name__ == "__main__":
    main()
