| model | energy score | 80% cov. | log loss | speed W1 m/s | gap W1 m | brake lag W1 s | motif JS | diversity | novelty ratio |
|---|---|---|---|---|---|---|---|---|---|
| kinxgb_actual_F2L | 0.369 | 0.72 | 0.934 | 0.26 | - | - | - | 0.69 | 1.31 |
| kinxgb_actual_L2F | 0.371 | 0.73 | 0.933 | 0.27 | - | - | - | 0.70 | 1.32 |
| kinxgb_summary_F2L | 0.368 | 0.72 | 0.954 | 0.26 | - | - | - | 0.69 | 1.31 |
| kinxgb_summary_L2F | 0.375 | 0.73 | 0.950 | 0.26 | - | - | - | 0.70 | 1.32 |
| stgnn_actual_F2L | 0.298 | 0.72 | 1.021 | 0.20 | 0.72 | 0.17 | 0.000 | 0.49 | 1.06 |
| stgnn_actual_L2F | 0.299 | 0.65 | 1.017 | 0.28 | 0.83 | 0.09 | 0.000 | 0.41 | 1.03 |
| stgnn_summary_F2L | 0.285 | 0.72 | - | 0.21 | - | - | - | 0.45 | 1.05 |
| stgnn_summary_L2F | 0.292 | 0.66 | - | 0.32 | - | - | - | 0.41 | 1.04 |
| flow_actual_F2L | 0.279 | 0.59 | 1.030 | 0.22 | 1.03 | 0.09 | 0.015 | 0.31 | 1.02 |
| flow_actual_L2F | 0.280 | 0.56 | 1.030 | 0.24 | 0.97 | 0.07 | 0.012 | 0.29 | 1.01 |
| flow_summary_F2L | 0.285 | 0.55 | - | 0.27 | - | - | - | 0.29 | 1.00 |
| flow_summary_L2F | 0.286 | 0.55 | - | 0.29 | - | - | - | 0.29 | 1.01 |

Base-rate log loss on the same windows: 1.123. Seed means of 3 runs; 2024 validation, every 4th window inside each battle.
