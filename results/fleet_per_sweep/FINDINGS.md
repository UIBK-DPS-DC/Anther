# Fleet/PER experiment: results and interpretation

## Completed checks

- **1,800 reference runs**, 180 configuration/policy groups, 10 independent
  trials each; 115,800 node records and 25,701 audited transmissions.
- Entire experiment repeated with **2 workers instead of 4**. All 1,800 run
  records and 115,800 node records match after excluding measured runtime fields;
  all 180 scientific summary groups match. Transmission audits are byte-identical.
  See `verification.json`.
- Reference sweep: 54.66 s wall time, including 4.85 s offline planning and plot/
  LaTeX generation. Cold lambda plans averaged 20.21 ms (7.20–56.28 ms), not
  sub-millisecond. Those plans are cached across trials; lookup time is separate.
- IEEEtran was compiled twice. Both single- and double-column figures passed
  without layout warnings. Original paper sources and all nine original PDFs
  match their pre-experiment hashes, including the user's pre-existing changes.

## Conditions

10 KiB per node, one gateway, hourly DR2–DR5 trajectory and randomized node link
caps/phases, independent downlink packet errors, geometric retransmission costs,
FCFS gateway queue. The primary SLA is **D(N)=8,000 sqrt(N) s**, Emax=4,000 J/node.
It is not a fixed deadline across different fleet sizes. Nominal/pressure gateway
budgets are 10%/5%, minus a common beacon reservation.

This uses the repository's released analytical FAST-LoRa adapter. No separate
upstream FAST-LoRa simulator checkout was found. These are **simulation results,
not hardware measurements**. Full assumptions and limitations are in
`experiments/fleet_per_sweep/README.md`.

## Selected summary: nominal gateway, PER=0.10

Numbers are mean ± sample SD over ten trials. P95 is computed within each
trial's fleet and then summarized across trials. Energy is per scheduled node;
all updates in this selected table were delivered, so it also equals energy per
delivered update. Joint feasibility means both deadline and budget are met.

| N | Policy | P95 completion (h) | Energy/node (J) | Joint feasibility (%) |
|---:|---|---:|---:|---:|
| 1 | Static A | 1.869 ± 0.785 | 108.05 ± 53.61 | 90 |
| 1 | Static C | 1.815 ± 0.040 | 2,616.30 ± 57.27 | 100 |
| 1 | Anther A/B/C | 1.686 ± 0.398 | 113.49 ± 69.36 | 100 |
| 25 | Static A | 25.367 ± 1.894 | 958.64 ± 82.43 | 0 |
| 25 | Static C | 45.811 ± 0.197 | 65,161.71 ± 234.50 | 0 |
| 25 | Anther A/B/C | 52.272 ± 1.042 | 1,770.76 ± 41.49 | 0 |
| 200 | Static A | 194.346 ± 10.206 | 6,717.74 ± 449.43 | 0 |
| 200 | Static C | 366.676 ± 0.332 | 521,492.22 ± 526.45 | 0 |
| 200 | Anther A/B/C | 354.521 ± 7.523 | 10,462.05 ± 221.97 | 0 |

For N=25, the 95% confidence intervals are:

| Policy | P95 completion (h) | Energy/node (J) |
|---|---:|---:|
| Static A | [24.012, 26.722] | [899.67, 1,017.61] |
| Static C | [45.670, 45.952] | [64,993.96, 65,329.46] |
| Anther A/B/C | [51.527, 53.017] | [1,741.09, 1,800.44] |

Full machine-readable statistics, including SD, CI bounds and valid-trial counts:
`summary.csv` and `summary.json`. `key_results.csv` is a narrower selected table.

## Numerical takeaways

1. **Static C saturates gateway capacity and wastes receive energy in queues.**
   At N=25/PER=0.10 it uses 99.5% of the available data duty budget, with 690.7 s
   mean request waiting time. Anther uses 40.9% and 1,770.76 J/node versus
   65,161.71 J/node for C: **97.28% lower energy**. However, Anther is slower in
   this particular comparison; do not claim a latency improvement here.
2. **Anther is not fleet-optimal under this FCFS/local-utility model.** At the
   same point it uses **84.72% more energy** than static A and has **106.06%
   greater P95 latency**. Selecting B can save energy for an individual weak-link
   node but consume more gateway airtime and delay other nodes. FCFS head-of-line
   blocking and a homogeneous predictor amplify that externality. These results
   do not support a blanket fleet-scale superiority claim over static A.
3. **PER adds the expected retransmission pressure.** For static C at N=25,
   increasing PER from 0 to 0.20 increases P95 completion from 41.275 to 51.538 h:
   **24.86%**, close to the expected 1/(1-PER)=1.25 factor. Adaptive policy results
   need not scale exactly by that factor because lambda and modes are replanned.
4. **Constraints become mostly infeasible in multi-node fleets.** Joint
   feasibility is at most 2% for N>=10 (2% at nominal N=10/PER=0, 1% at PER=0.02,
   otherwise zero). Infeasible plans are retained and their fallback transfers
   are simulated, not silently excluded. At N=25/PER=0.10 every Anther link-cap
   plan is predicted infeasible; the plotted run is its energy-conserving fallback.
5. **Queue pressure changes mode occupancy.** At N=25/PER=0.10, Anther's
   delivered-fragment shares are approximately A/B/C = 59.1%/40.9%/0% under the
   nominal budget and 90.1%/9.9%/0% with 5% available. Class C is selected in the
   nominal N=1/PER=0.20 case (10% mean fragment share across trials), so the
   dynamic candidate set does exercise all three classes.
6. **Horizon censoring matters at extreme load.** With 5% available, N=200 and
   PER=0.10, only 10.55% of static-C updates finish within 30 days. At PER=0.20,
   none finish; energy/delivered is correctly null. Across the experiment, 3,789
   node records are horizon-censored, not successful updates. No retry-limit
   failures occurred.

## Important anomalies and limits

- There are **75 nonmonotone lambda grids out of 240** offline link-cap plans.
  This is why the new solver samples/brackets feasible pockets instead of
  blindly applying a globally monotone binary search. The result is the best
  evaluated feasible lambda, not proof of the global fleet optimum.
- Under some conditions, reducing the available gateway budget makes Anther
  choose fewer B packets and can improve its overall result despite the smaller
  resource budget. For N=25/PER=0.10, its P95 time drops from 52.27 to 32.47 h
  when the selected fallback shifts toward A. That is a policy/queue interaction,
  **not** a claim that reducing physical capacity inherently improves service.
- FCFS explicitly allows receive-window head-of-line blocking; the results
  should not be generalized to an optimal or work-conserving ChirpStack scheduler.
  The low A utilization (17.2% at N=25/PER=0.10) reflects window waiting as well
  as airtime. A work-conserving, opportunity-aware scheduler is a follow-up study,
  not an unreported assumption of this experiment.
- The new experiment enforces the physical airtime duty-cycle floor, rather than
  treating the older 5-s application pacing constant as an always-legal gateway
  interval. A full 49-byte B/C data fragment has a 64-byte framed PHY payload;
  its SF12 airtime and nominal data budget imply approximately **28.30 s** between
  gateway starts. This differs from older throughput assumptions without changing
  their code or results. Do not directly merge these new absolute latencies with
  hardware figures measured under other pacing/regulatory settings.

## Reproduction and files

```sh
python3 -m venv /tmp/opencode/fleet-per-venv
/tmp/opencode/fleet-per-venv/bin/python -m pip install -r experiments/fleet_per_sweep/requirements.txt
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m unittest experiments.fleet_per_sweep.test_experiment -v
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.run --workers 4
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.verify
```

To repeat the reproducibility check:

```sh
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.run \
  --workers 2 --output /tmp/opencode/fleet_per_reproduction \
  --plots-dir /tmp/opencode/fleet_per_reproduction/plots --skip-latex
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.verify \
  --compare /tmp/opencode/fleet_per_reproduction
```

Only new experiment files/artifacts were created. Existing modifications listed
by git before the run were not reverted or overwritten.

| Purpose | New paths |
|---|---|
| Configuration | `experiments/fleet_per_sweep/config.json` |
| Adapter and solver | `experiments/fleet_per_sweep/model.py` |
| Gateway/ARQ engine | `experiments/fleet_per_sweep/simulator.py` |
| Runner and aggregation | `experiments/fleet_per_sweep/run.py` |
| Plot/LaTeX generation | `experiments/fleet_per_sweep/plots.py` |
| Integrity/reproducibility audit | `experiments/fleet_per_sweep/verify.py` |
| Tests | `experiments/fleet_per_sweep/test_experiment.py` |
| Package, dependencies, methods | `experiments/fleet_per_sweep/__init__.py`, `requirements.txt`, `README.md` |
| Raw data | `results/fleet_per_sweep/raw_runs.csv`, `raw_nodes.csv`, `audit_events.csv` |
| Statistics | `results/fleet_per_sweep/summary.csv`, `summary.json`, `key_results.csv` |
| Provenance/plans | `results/fleet_per_sweep/manifest.json`, `config.resolved.json`, `solver_plans.json`, `verification.json` |
| Reports | `results/fleet_per_sweep/REPORT.md`, `FINDINGS.md` |
| IEEEtran verification | `results/fleet_per_sweep/latex_smoke.tex`, `latex_smoke.log`, `latex_smoke.pdf` (plus generated `.aux`) |
| Required PDFs | `figures/plots/fleet_scaling_comparison.pdf`, `figures/plots/per_sensitivity_comparison.pdf` |
| Pressure-regime PDF | `figures/plots/fleet_scaling_gateway_pressure.pdf` |
