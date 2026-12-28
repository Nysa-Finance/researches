# RWA Prime Optimizer — Report sintetico

*Vault USDC da $300K su 20 reserve Kamino. Dati orari 30 ago → 28 dic 2026.
Tutti i risultati sono out-of-sample e aggiustati per l'impatto del deposito.*

## Metodologia

Ottimizzazione media–varianza rolling, risolta **una volta al giorno** usando
solo dati trailing:

```
max   Σᵢ wᵢ·μᵢ·Dᵢ/(Dᵢ+C·wᵢ)   rendimento atteso, diluito dal nostro deposito
    − λ·wᵀΣw                   rischio varianza APY (μ: media 24h; Σ: 168h, shrinkage 30%)
    − γ·Σ wᵢ·pᵢ                penalità pin lineare (pᵢ = P(UR>0.98 nelle prossime 24h))
    − γ₂·wᵀPw                  penalità pin congiunta (P = co-occorrenza dei pin, 3 settimane)
s.t.  Σw ≤ 1,   0 ≤ wᵢ ≤ min(25%, ALᵢ/(0.8·C))
```

- **Impatto del deposito**: il nostro capitale entra nel supply e diluisce
  l'APY (`Dᵢ/(Dᵢ+C·wᵢ)`); ignorarlo sovrastima il rendimento di ~1 punto.
- **pᵢ** è predittivo (probabilità di sforare UR 0.98 prima del prossimo
  ribilanciamento), condizionato sull'UR corrente; calibrazione verificata su
  2.025 previsioni mercato-giorno.
- **γ₂·wᵀPw** = valore atteso del *quadrato* della frazione di book congelata:
  penalizza i mercati che si bloccano *insieme* (gli eventi sistemici tipo
  30 ottobre, invisibili alla penalità lineare).
- I pesi vengono mantenuti 24h e valutati ora per ora sui dati successivi
  (nessun look-ahead).

## Setup di produzione

**λ=1 · γ=1 · γ₂=25 · copertura liquidità 0.8× · cap per mercato 25%**

| Metrica | Valore |
|---|---|
| APY realizzato | **6.33%** (std 1.36) — equal weight: 5.00% |
| Esposizione a mercati pinned (UR>0.98) | 3.9% |
| Prelevabile istantaneo: mediana / 5° pct / worst | ~99% / 86% / 18% |
| Turnover medio | 17%/giorno (~$51K) |

Allocazione corrente (27 dic): `4QKFoF` 25% · `AYL4LM` 25% · `EW9vT7` 22.3% ·
`9dAj2A` 15.0% · `EfMKdL` 8.7% · `DD4RN8` 3.6%.

## Criteri di valutazione delle iterazioni

Ogni configurazione (sweep su λ, γ, γ₂, moltiplicatore di copertura 0.5–1.5×,
cap 15–28%) è stata giudicata su: APY impact-adjusted e sua volatilità,
esposizione pinned, distribuzione del prelevabile istantaneo
(media/mediana/5° pct/ora peggiore), turnover. Risultato chiave degli sweep:
il guadagno di APY per unità di liquidità ceduta è decrescente, e il budget di
rischio rende di più speso sulla **correlazione** dei pin (γ₂) che sul loro
livello (γ) — a parità di APY il termine quadratico domina la scala lineare.

## Rischio di coda

Lo stress sistemico è episodico, non cronico: eventi con ≥30% dei mercati
pinned ~1 volta/mese (10–20h); classe "30 ottobre" (≥50% dei mercati): 1 evento
in 120 giorni → stima ~3/anno, CI molto largo, con clustering a fine mese.
Limiti noti: campione di 4 mesi, lato borrow modellato al primo ordine,
rischio smart-contract/concentrazione non prezzato.

*Modello di riferimento: `backtest_mv_daily.py` (repo liquidvault).*
