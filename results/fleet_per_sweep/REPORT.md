# Fleet/PER sweep

Runs: 1800; seed: 20261130; commit: `0af668d9c744745e2e991e16d5431a830e0baae6`.
Wall time: 54.66 s; offline planning: 4.85 s.

95% Student-t intervals use independent trial means, not pooled nodes.
Full tables: `summary.csv`, `summary.json`; selected columns: `key_results.csv`.

| Regime | N | PER | Policy | P95 time (h) | Energy/delivered (J) | Feasible (%) | Solver infeasible (%) |
|---|---:|---:|---|---:|---:|---:|---:|
| nominal | 1 | 0.00 | static_a | 1.710 | 99.14 | 90.0 | — |
| nominal | 1 | 0.00 | static_c | 1.643 | 2367.23 | 100.0 | — |
| nominal | 1 | 0.00 | anther_abc | 1.545 | 104.10 | 100.0 | 0.0 |
| nominal | 1 | 0.20 | static_a | 2.174 | 126.40 | 60.0 | — |
| nominal | 1 | 0.20 | static_c | 2.029 | 2917.42 | 100.0 | — |
| nominal | 1 | 0.20 | anther_abc | 1.892 | 396.09 | 100.0 | 0.0 |
| nominal | 25 | 0.00 | static_a | 23.012 | 875.29 | 0.0 | — |
| nominal | 25 | 0.00 | static_c | 41.275 | 59343.42 | 0.0 | — |
| nominal | 25 | 0.00 | anther_abc | 44.453 | 1547.84 | 0.0 | 100.0 |
| nominal | 25 | 0.20 | static_a | 28.635 | 1071.58 | 0.0 | — |
| nominal | 25 | 0.20 | static_c | 51.538 | 73023.09 | 0.0 | — |
| nominal | 25 | 0.20 | anther_abc | 53.579 | 1783.14 | 0.0 | 100.0 |
| nominal | 200 | 0.00 | static_a | 175.174 | 6065.00 | 0.0 | — |
| nominal | 200 | 0.00 | static_c | 330.284 | 474852.37 | 0.0 | — |
| nominal | 200 | 0.00 | anther_abc | 294.999 | 8703.39 | 0.0 | 100.0 |
| nominal | 200 | 0.20 | static_a | 218.760 | 7546.20 | 0.0 | — |
| nominal | 200 | 0.20 | static_c | 412.210 | 583207.31 | 0.0 | — |
| nominal | 200 | 0.20 | anther_abc | 390.436 | 11447.27 | 0.0 | 100.0 |
| gateway_pressure | 1 | 0.00 | static_a | 1.710 | 99.14 | 90.0 | — |
| gateway_pressure | 1 | 0.00 | static_c | 3.322 | 4792.14 | 0.0 | — |
| gateway_pressure | 1 | 0.00 | anther_abc | 1.710 | 99.14 | 90.0 | 10.0 |
| gateway_pressure | 1 | 0.20 | static_a | 2.174 | 126.40 | 60.0 | — |
| gateway_pressure | 1 | 0.20 | static_c | 4.098 | 5907.20 | 0.0 | — |
| gateway_pressure | 1 | 0.20 | anther_abc | 2.174 | 126.40 | 60.0 | 50.0 |
| gateway_pressure | 25 | 0.00 | static_a | 26.218 | 990.16 | 0.0 | — |
| gateway_pressure | 25 | 0.00 | static_c | 83.423 | 120101.03 | 0.0 | — |
| gateway_pressure | 25 | 0.00 | anther_abc | 29.927 | 1000.19 | 0.0 | 100.0 |
| gateway_pressure | 25 | 0.20 | static_a | 32.596 | 1208.71 | 0.0 | — |
| gateway_pressure | 25 | 0.20 | static_c | 104.175 | 147794.22 | 0.0 | — |
| gateway_pressure | 25 | 0.20 | anther_abc | 66.944 | 2114.42 | 0.0 | 100.0 |
| gateway_pressure | 200 | 0.00 | static_a | 207.933 | 7503.77 | 0.0 | — |
| gateway_pressure | 200 | 0.00 | static_c | 667.586 | 960995.73 | 0.0 | — |
| gateway_pressure | 200 | 0.00 | anther_abc | 237.965 | 7383.50 | 0.0 | 100.0 |
| gateway_pressure | 200 | 0.20 | static_a | 259.821 | 9293.68 | 0.0 | — |
| gateway_pressure | 200 | 0.20 | static_c | 720.000 | — | 0.0 | — |
| gateway_pressure | 200 | 0.20 | anther_abc | 298.578 | 9137.17 | 0.0 | 100.0 |
