# RAFA_ZS vs MOMENT_ZS — TSB-AD-U (VUS-PR by subdataset)

_Snapshot taken while the RAFA_ZS full benchmark is still running (partial)._

## Setup

| | RAFA_ZS | MOMENT_ZS |
|---|---|---|
| HPs | `slidingWindow=100, n_neighbors=1, use_distance=True, use_anomaly=True, use_aux=False` | `win_size=64` |
| Status | **partial — 56/349 series** (NAB, WSD, MSL, Stock) | **full 337-series eval** (leaderboard baseline) |
| Metric | mean VUS-PR per subdataset (threshold-free, ranking-based) | same |

## Per-subdataset VUS-PR (each method over its own series)

| Subdataset | RAFA n | RAFA VUS-PR | MOMENT n | MOMENT VUS-PR | Δ (M−R) |
|---|--:|--:|--:|--:|--:|
| NAB | 23 | 0.1561 | 10 | 0.3107 | +0.1546 |
| WSD | 20 | 0.0099 | 20 | 0.4192 | +0.4093 |
| MSL | 7 | 0.2884 | 7 | 0.5191 | +0.2307 |
| Stock | 6 | 0.4325 | 8 | 0.6427 | +0.2102 |
| Daphnet | – | – | 1 | 0.5193 | – |
| MITDB | – | – | 7 | 0.1397 | – |
| SMD | – | – | 33 | 0.7399 | – |
| LTDB | – | – | 8 | 0.4402 | – |
| MGAB | – | – | 8 | 0.0043 | – |
| SED | – | – | 2 | 0.0356 | – |
| SVDB | – | – | 18 | 0.2751 | – |
| TAO | – | – | 2 | 0.9378 | – |
| IOPS | – | – | 15 | 0.2951 | – |
| NEK | – | – | 8 | 0.7029 | – |
| CATSv2 | – | – | 1 | 0.2805 | – |
| TODS | – | – | 13 | 0.5948 | – |
| Power | – | – | 1 | 0.0755 | – |
| UCR | – | – | 70 | 0.0724 | – |
| SMAP | – | – | 17 | 0.6194 | – |
| SWaT | – | – | 1 | 0.1062 | – |
| YAHOO | – | – | 30 | 0.2079 | – |
| Exathlon | – | – | 30 | 0.8062 | – |
| OPPORTUNITY | – | – | 27 | 0.0710 | – |
| **ALL** | **56** | **0.1500** | **337** | **0.3644** | **+0.2144** |

## Same-series comparison (only series present in BOTH CSVs: 43)

FAIR comparison — identical series, only the detector differs:

| Subdataset | n | RAFA VUS-PR | MOMENT VUS-PR | Δ (M−R) |
|---|--:|--:|--:|--:|
| NAB | 10 | 0.1212 | 0.3107 | +0.1895 |
| WSD | 20 | 0.0099 | 0.4192 | +0.4093 |
| MSL | 7 | 0.2884 | 0.5191 | +0.2307 |
| Stock | 6 | 0.4325 | 0.5462 | +0.1137 |
| **ALL** | **43** | **0.1401** | **0.4279** | **+0.2878** |

## Notes
- **MOMENT-ZS full-eval mean VUS-PR ≈ 0.36** — this matches the TSB-AD leaderboard "MOMENT (ZS) = 0.38" (leaderboard may use a slightly different 350-file file-list or metric version; same order).
- RAFA_ZS is far behind on ranking metrics (VUS-PR, AUC-PR) even on the partial set. The partial set is biased toward the head of the file list (NAB + long WSD series where RAFA scores near 0).
- PA-F1 and Affiliation-F remain respectable for RAFA (~0.55 / ~0.76) — it is finding some anomalous points, but the ranking quality is poor.
- Will be regenerated once the full 349-series run finishes.
