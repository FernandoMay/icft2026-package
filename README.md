# Adaptive Financial Anomaly Detection — ICFT 2026

Multi-resolution stochastic signal processing + HMM + deep ensemble + RL-adaptive thresholding for financial anomaly detection.

## Contents

| Directory | Description |
|-----------|-------------|
| `simulator/` | Financial data generator, wavelet analysis, HMM, ensemble detectors, Q-learning threshold |
| `paper/` | Springer CCIS paper (7 pages, 5 figures) |
| `pres/` | Beamer presentation (12 slides) |

## Performance

| Method | F1 | Latency (steps) |
|--------|:--:|:---------------:|
| LSTM (best) | **0.115** | 45.2 |
| Static Ensemble | 0.075 | 20.3 |
| XGBoost | 0.073 | 50.4 |
| RL-Adaptive | 0.064 | 28.3 |

**Author:** Fernando May Fuentes — IPN UPIITA / Beihang University
**Conference:** 7th Int. Conf. on Financial Technology (ICFT 2026), Istanbul, Türkiye
**Contact:** fmayf1500@alumno.ipn.mx
