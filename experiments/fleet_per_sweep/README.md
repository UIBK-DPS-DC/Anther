# Fleet contention and packet errors

**Presentation update:** fleet figures now use a 2×2 single-column layout;
PER remains single-column. All plots use the shared 6-pt compact styling.
See `scripts/figure_layout.md` for current placement. The saved experiment
manifest and verification report retain their original provenance; strict hash
verification against that manifest will detect these intentional presentation
changes. Replot from saved statistics by calling `plots.plot_results`; no new
Monte Carlo runs are needed.

An isolated experiment around this repository's FAST-LoRa analytical adapter and
Anther models. It does **not** change the existing simulator, hardware analysis,
figure generators, or table solver. There is no separate upstream FAST-LoRa source
tree in this checkout: this is an extension of the released analytical adapter,
not a claim of integration with an unavailable upstream event simulator.

## Reproduce

From the repository root, with Python 3.10+ and `pdflatex`/`IEEEtran` installed:

```sh
python3 -m venv /tmp/opencode/fleet-per-venv
/tmp/opencode/fleet-per-venv/bin/python -m pip install -r experiments/fleet_per_sweep/requirements.txt
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m unittest experiments.fleet_per_sweep.test_experiment -v
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.run --workers 4
/tmp/opencode/fleet-per-venv/bin/python -B -m experiments.fleet_per_sweep.verify
```

Use a new output directory for variants, rather than overwriting the reference
experiment. For an exact measured DS-CNN rank-8 INT8 payload and a fixed deadline:

```sh
/tmp/opencode/fleet-per-venv/bin/python -B -m experiments.fleet_per_sweep.run \
  --payload-bytes 8346 --fixed-deadline 36000 \
  --output results/fleet_per_sweep_fixed \
  --plots-dir results/fleet_per_sweep_fixed/plots --workers 4
```

`--trials 1 --skip-latex` is a smoke test, **not** the reported experiment.
The delivered reference sweep was also repeated with two workers; all scientific
CSV/summary values match and transmission audits are byte-identical. To repeat
that check, use a separate output directory and compare it:

```sh
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.run \
  --workers 2 --output /tmp/opencode/fleet_per_reproduction \
  --plots-dir /tmp/opencode/fleet_per_reproduction/plots --skip-latex
/tmp/opencode/fleet-per-venv/bin/python -B -W error -m experiments.fleet_per_sweep.verify \
  --compare /tmp/opencode/fleet_per_reproduction
```

Recreate the PDFs from saved statistics without rerunning simulations:

```sh
/tmp/opencode/fleet-per-venv/bin/python -B -m experiments.fleet_per_sweep.verify --replot
```

## Predeclared design

- One unicast gateway; N = 1, 10, 25, 50, 100, 200.
- Downlink PER = 0, 0.02, 0.05, 0.10, 0.20; independent Bernoulli errors on
  data and class directives, with separate seeded streams per node.
- Static A, static C, and dynamic Anther over A/B/C; 10 independent trials per
  point, in both gateway regimes: **1,800 simulation runs** in total.
- A 10 KiB representative model-update workload. It is not mislabeled as the
  exact size of a particular checkpoint. Actual DS-CNN version-3-to-4 files:

  | Encoding | Bytes |
  | --- | ---: |
  | LoRA rank 2 + INT8 | 2,940 |
  | LoRA rank 4 + INT8 | 4,742 |
  | LoRA rank 8 + INT8 | 8,346 |
  | INT8-only delta | 17,619 |
  | FP32 update | 61,838 |

- A **fleet-size-dependent maintenance SLA**, D(N) = 8,000 sqrt(N) seconds,
  shared by every policy at the same N; fixed per-node budget 4,000 J.
  This gives larger fleets a longer maintenance window, but less than linear
  scaling. It is **not a fixed-deadline comparison across different N**. Both
  absolute latency and the actual deadline are retained; `--fixed-deadline`
  provides a fixed-SLA variant.
- Nominal gateway airtime budget 10%; pressure regime 5% available to updates
  (the other half of the 10% regulatory budget is reserved for background
  traffic). Beacon capacity is reserved once per gateway in both regimes and
  all policies. No background packets are explicitly simulated.
- Health uplinks every 60 s, checked against their SF-dependent 1% duty-cycle
  floor. The hourly DR5→DR4→DR3→DR2→DR3→DR4 profile is imported unchanged from
  `scripts/anther_model.py`. Node-specific maximum DR is determined by the
  adapter's RSS/path-loss function plus 6 dB Gaussian shadowing.
- Nodes below the DR2 sensitivity threshold are still assigned the DR2 floor;
  the imposed PER describes their downlink reliability. Their count/RSS is
  recorded. This is a controlled DR/PER experiment, **not** a coverage/outage
  or interference/collision study.

Positions, link caps, initial report/ping phases and random seeds are paired
between policies at each configuration/trial. Distinct trial indices are
independent. Increasing PER uses the same underlying per-node uniform streams
for paired comparisons; different policies may consume different numbers of
draws because their fragmentation and switching differ.

## MAC and gateway model

The experiment imports the existing `lora_toa`, `DR_PARAMS`, ADR schedule and
FAST-LoRa RSS helper read-only. New queue/ARQ and load-aware costs are confined to
this directory. It deliberately does not call the old single-transfer solver:
that solver can reject an intermediate feasible solution solely because lambda=1
exceeds the energy budget.

Each node has at most one outstanding unicast request. The gateway uses **FCFS**;
the oldest request can block the head while awaiting RX1 or a B ping slot. This
is fair in request-arrival order but is **not an optimal or work-conserving
opportunistic scheduler**. Consequently latency reflects both duty-cycle
pressure and receive-window head-of-line blocking; a better network-server
scheduler may yield different results.

Every data/control transmission reserves airtime divided by the available data
duty cycle before the next transmission can start. A uses negotiated RX1 at
DR2–DR5. B/C use SF12, 125 kHz, 51-byte application MTU. Usable payload subtracts
the existing server's 2-byte fragment header; airtime includes 13 bytes of
LoRaWAN overhead. Those framing additions are local to this experiment, not
retroactive changes to older paper figures.

A waits for its next report/RX1 opportunity; B uses node-specific 7.68-s ping
phases and initially waits for the next 128-s beacon; C listens continuously.
Periodic beacon airtime (17 PHY bytes at SF9) is a fixed average reservation,
not an explicit beacon collision timeline. B receive-check/beacon coefficients
and the 0.7/0.4/0.22/0.004 W power states follow the released model. In particular,
this is not a full PHY-accurate Class B beacon acquisition implementation.

Downlink loss triggers retransmission of the same byte offset, with up to 12
attempts. A changed DR may require a smaller legal fragment. Success/failure
feedback is assumed immediate and free: ACK packet airtime, lost ACKs, FEC,
multicast, uplink collisions, gateway RX/TX half-duplex interference and beacon
loss/desynchronization are **not** modeled. Do not describe this experiment as
validation of a complete LoRaWAN FUOTA protocol stack.

Energy is integrated throughout each node's actual residence in A, B or C,
including time waiting behind other nodes. Missed A opportunities still incur
periodic uplink/RX-window costs. B accounts for scheduled ping/beacon checks; C
continues receiving during queue waits. Mode directives consume gateway capacity,
can be lost, and must be delivered before changing class. B acquisition delay,
120-s minimum dwell and 5% utility hysteresis are included. Transfers are not
aborted simply because their deadline or budget is exceeded.

## Lambda search and interpretation

The offline predictor uses equal airtime sharing, homogeneous FCFS opportunity
delays and n_eff = n/(1-PER). It evaluates the exogenous ADR trajectory without
knowing the sampled errors. Each DR-cap group gets a lambda plan for the same
fleet/PER/SLA. The runtime utility re-evaluates classes as remaining bytes, DR
and the number of active nodes change.

The guarded solver samples 17 lambda values, bisects transitions into/out of
joint feasibility to tolerance 0.001, and selects the minimum predicted energy
among evaluated feasible points. It flags nonmonotone grids rather than assuming
global monotonicity. Narrow feasible pockets between grid samples can be missed;
lambda-star is **not a proof of the global fleet optimum**. Infeasible predictions
fall back to the lowest predicted-energy sampled plan, still simulate delivery,
and remain in every feasibility denominator. The predictor is homogeneous while
actual fleets are heterogeneous: predicted and observed feasibility can differ.

The local per-node utility does not internalize the energy/latency externality
that a longer B/C transmission imposes on other queued devices. Anther need not
beat static A for every fleet or SLA; report such cases instead of tuning them
away. A 30-day simulation horizon prevents unbounded runs. Unfinished updates
have null completion times and horizon-restricted latency in the summaries,
**not** fictitious successful completions.

## Outputs and statistics

`results/fleet_per_sweep/` contains:

- `raw_runs.csv`: one row per trial/policy, seeds, commit/config hash, QoS,
  gateway utilization, queue delay, class occupancy, solver lookup and run time.
- `raw_nodes.csv`: every node's location/link, actual energy/completion, loss
  and switch counts, class residence/fragment shares and lambda/solver status.
- `audit_events.csv`: full transmission audits for trial 0, N=25, PER=0.10,
  every policy/regime, including eligibility, airtime and the next legal start.
- `solver_plans.json`: predicted outcomes, grid monotonicity, evaluation counts
  and measured **cold planning runtime** per fleet/PER/link-cap plan. Plans are
  reused across trials; per-run lookup time is not presented as cold runtime.
- `summary.csv` / `summary.json`: mean, sample SD, 95% Student-t interval and
  valid-trial count for each metric. Statistical replicates are trials, **not
  correlated nodes**. Intervals for proportions are clipped to [0,1].
- `key_results.csv` / `REPORT.md`: selected numbers for the manuscript.
- `config.resolved.json` / `manifest.json`: full parameters, seed, git status,
  source/PDF SHA-256 hashes, versions, command, runtimes and LaTeX checks.
- `latex_smoke.tex`, `.log`, `.pdf`: compiled IEEEtran single/double-column check.

Delivery success, deadline success, budget success, and joint feasibility are
separate metrics. `energy_per_delivered_j` is **all fleet energy divided by the
number of delivered updates**, including energy wasted on failed updates. It is
null when nothing was delivered. `energy_per_feasible_j` instead uses the number
meeting both constraints. The fleet plot uses energy/node so censored workloads
are not hidden by undefined success-normalized ratios.

Gateway utilization is data/control airtime divided by the accounting horizon
and the available **data** duty budget, not percent radio-on time. The horizon
includes the last transmission's mandatory off-time. The PHY airtime fraction
and all denominators are also saved. Queue delay includes receive-opportunity
waiting; `mean_gateway_backlog_s` separates the already-booked gateway delay.

New PDFs only:

- `figures/plots/fleet_scaling_comparison.pdf`: nominal budget, PER=0.10;
  P95 completion, energy/node, joint feasibility and data duty-budget utilization.
- `figures/plots/fleet_scaling_gateway_pressure.pdf`: the same at 5% available.
- `figures/plots/per_sensitivity_comparison.pdf`: N=25, nominal budget;
  P95 completion and energy/delivered update versus PER.

Shading is the 95% trial-level confidence interval. Styling imports the existing
palette/export helper, currently 6-point embedded TrueType text, fixed 3.5-in
single-column widths for all three fleet/PER PDFs. `pdflatex` is run twice; missing
IEEEtran, errors or overfull figure/caption boxes fail the experiment. This checks
the supplied template, not an unavailable manuscript source. All pre-existing
paper sources/PDFs are hash-checked against their pre-run contents.
