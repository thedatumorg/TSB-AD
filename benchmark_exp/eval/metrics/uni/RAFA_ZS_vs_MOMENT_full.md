# RAFA_ZS vs MOMENT_ZS — TSB-AD-U (final, full run)

_RAFA_ZS full 350-series run complete (no failures). MOMENT_ZS: 337-series full eval (leaderboard baseline).

## Setup

| | RAFA_ZS | MOMENT_ZS |
|---|---|---|
| HPs | `slidingWindow=100, n_neighbors=1, use_distance=True, use_anomaly=True, use_aux=False` | `win_size=64` |
| Status | **full 350 series** | full 337 series |
| Metric | mean VUS-PR per subdataset (threshold-free, ranking-based) | same |

## Per-subdataset VUS-PR (each method over its own series)

| Subdataset | RAFA n | RAFA VUS-PR | MOMENT n | MOMENT VUS-PR | Δ (M−R) |
|---|--:|--:|--:|--:|--:|
| UCR | 70 | 0.1501 | 70 | 0.0724 | -0.0777 |
| SMD | 33 | 0.0560 | 33 | 0.7399 | 0.6838 |
| Exathlon | 30 | 0.2395 | 30 | 0.8062 | 0.5667 |
| YAHOO | 30 | 0.0679 | 30 | 0.2079 | 0.1400 |
| OPPORTUNITY | 27 | 0.0774 | 27 | 0.0710 | -0.0064 |
| WSD | 20 | 0.0099 | 20 | 0.4192 | 0.4093 |
| SVDB | 18 | 0.1238 | 18 | 0.2751 | 0.1514 |
| SMAP | 17 | 0.2781 | 17 | 0.6194 | 0.3414 |
| NAB | 23 | 0.1561 | 10 | 0.3107 | 0.1546 |
| IOPS | 15 | 0.0406 | 15 | 0.2951 | 0.2545 |
| TODS | 13 | 0.6103 | 13 | 0.5948 | -0.0154 |
| LTDB | 8 | 0.4032 | 8 | 0.4402 | 0.0370 |
| MGAB | 8 | 0.0043 | 8 | 0.0043 | 0.0001 |
| NEK | 8 | 0.0864 | 8 | 0.7029 | 0.6164 |
| Stock | 8 | 0.5557 | 8 | 0.6427 | 0.0870 |
| MITDB | 7 | 0.0657 | 7 | 0.1397 | 0.0740 |
| MSL | 7 | 0.2884 | 7 | 0.5191 | 0.2307 |
| SED | 2 | 0.0435 | 2 | 0.0356 | -0.0079 |
| TAO | 2 | 0.9297 | 2 | 0.9378 | 0.0081 |
| CATSv2 | 1 | 0.0553 | 1 | 0.2805 | 0.2251 |
| Daphnet | 1 | 0.0640 | 1 | 0.5193 | 0.4553 |
| Power | 1 | 0.0988 | 1 | 0.0755 | -0.0233 |
| SWaT | 1 | 0.0946 | 1 | 0.1062 | 0.0116 |
| **ALL** | **350** | **0.1602** | **337** | **0.3644** | **+0.2042** |

## Same-series comparison (series present in BOTH CSVs: 337)

FAIR comparison — identical series, only the detector differs:

| Subdataset | n | RAFA VUS-PR | MOMENT VUS-PR | Δ (M−R) |
|---|--:|--:|--:|--:|
| UCR | 70 | 0.1501 | 0.0724 | -0.0777 |
| SMD | 33 | 0.0560 | 0.7399 | 0.6838 |
| Exathlon | 30 | 0.2395 | 0.8062 | 0.5667 |
| YAHOO | 30 | 0.0679 | 0.2079 | 0.1400 |
| OPPORTUNITY | 27 | 0.0774 | 0.0710 | -0.0064 |
| WSD | 20 | 0.0099 | 0.4192 | 0.4093 |
| SVDB | 18 | 0.1238 | 0.2751 | 0.1514 |
| SMAP | 17 | 0.2781 | 0.6194 | 0.3414 |
| IOPS | 15 | 0.0406 | 0.2951 | 0.2545 |
| TODS | 13 | 0.6103 | 0.5948 | -0.0154 |
| NAB | 10 | 0.1212 | 0.3107 | 0.1895 |
| LTDB | 8 | 0.4032 | 0.4402 | 0.0370 |
| MGAB | 8 | 0.0043 | 0.0043 | 0.0001 |
| NEK | 8 | 0.0864 | 0.7029 | 0.6164 |
| Stock | 8 | 0.5557 | 0.6427 | 0.0870 |
| MITDB | 7 | 0.0657 | 0.1397 | 0.0740 |
| MSL | 7 | 0.2884 | 0.5191 | 0.2307 |
| SED | 2 | 0.0435 | 0.0356 | -0.0079 |
| TAO | 2 | 0.9297 | 0.9378 | 0.0081 |
| CATSv2 | 1 | 0.0553 | 0.2805 | 0.2251 |
| Daphnet | 1 | 0.0640 | 0.5193 | 0.4553 |
| Power | 1 | 0.0988 | 0.0755 | -0.0233 |
| SWaT | 1 | 0.0946 | 0.1062 | 0.0116 |
| **ALL** | **337** | **0.1594** | **0.3644** | **+0.2051** |

## Overall mean metrics (each method over its own series)

| Metric | RAFA_ZS (n=350) | MOMENT_ZS (n=337) | Δ (M−R) |
|---|--:|--:|--:|
| VUS-PR | 0.1602 | 0.3644 | +0.2042 |
| AUC-PR | 0.1123 | 0.2986 | +0.1862 |
| AUC-ROC | 0.5528 | 0.6833 | +0.1306 |
| VUS-ROC | 0.6101 | 0.7479 | +0.1378 |
| Standard-F1 | 0.1899 | 0.3493 | +0.1594 |
| PA-F1 | 0.5997 | 0.5906 | -0.0091 |
| Event-based-F1 | 0.3126 | 0.4847 | +0.1721 |
| R-based-F1 | 0.2648 | 0.3564 | +0.0916 |
| Affiliation-F | 0.7898 | 0.8547 | +0.0649 |

## RAFA_ZS per-subdataset ranking (VUS-PR)

| Subdataset | n | RAFA VUS-PR | MOMENT VUS-PR (if available) |
|---|--:|--:|--:|
| TAO | 2 | 0.9297 | 0.9378 |
| TODS | 13 | 0.6103 | 0.5948 |
| Stock | 8 | 0.5557 | 0.6427 |
| LTDB | 8 | 0.4032 | 0.4402 |
| MSL | 7 | 0.2884 | 0.5191 |
| SMAP | 17 | 0.2781 | 0.6194 |
| Exathlon | 30 | 0.2395 | 0.8062 |
| NAB | 23 | 0.1561 | 0.3107 |
| UCR | 70 | 0.1501 | 0.0724 |
| SVDB | 18 | 0.1238 | 0.2751 |
| Power | 1 | 0.0988 | 0.0755 |
| SWaT | 1 | 0.0946 | 0.1062 |
| NEK | 8 | 0.0864 | 0.7029 |
| OPPORTUNITY | 27 | 0.0774 | 0.0710 |
| YAHOO | 30 | 0.0679 | 0.2079 |
| MITDB | 7 | 0.0657 | 0.1397 |
| Daphnet | 1 | 0.0640 | 0.5193 |
| SMD | 33 | 0.0560 | 0.7399 |
| CATSv2 | 1 | 0.0553 | 0.2805 |
| SED | 2 | 0.0435 | 0.0356 |
| IOPS | 15 | 0.0406 | 0.2951 |
| WSD | 20 | 0.0099 | 0.4192 |
| MGAB | 8 | 0.0043 | 0.0043 |

## Head-to-head (per-series, common series)

- RAFA wins: 100 | MOMENT wins: 237 | ties: 0 (of 337)
- Win rate: RAFA 29.7% vs MOMENT 70.3%
