"""Run the complete experiment: python -m experiments.fleet_per_sweep.run."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import scipy
from scipy.stats import t as student_t

from .model import ROOT, Model, solve
from .simulator import simulate

STATE = None
GROUPS = ("regime", "fleet_size", "per", "payload_bytes", "policy")
METRICS = (
    "latency_mean_s", "latency_p95_s", "fleet_completion_s", "energy_mean_j",
    "energy_total_j", "energy_per_delivered_j", "energy_per_feasible_j",
    "delivery_success_rate", "deadline_rate", "budget_rate", "feasibility_rate", "fleet_feasible",
    "solver_infeasible_rate", "solver_nonmonotone_rate", "lambda_mean",
    "gateway_airtime_fraction", "gateway_duty_budget_utilization", "queue_delay_mean_s",
    "queue_delay_p95_s", "inter_fragment_mean_s", "realized_per", "switches_mean",
    "fragment_share_A", "fragment_share_B", "fragment_share_C",
    "time_share_A", "time_share_B", "time_share_C", "run_wall_s", "solver_lookup_runtime_s",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    path = Path(path)
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def init_worker(state):
    global STATE
    STATE = state


def worker(job):
    regime, size, per, policy, trial = job
    config, plans, commit, config_sha = STATE
    key = f"{regime['name']}|{size}|{per}|{policy}"
    chosen = plans.get(key, {})
    audit = size == config["per_plot_fleet_size"] and per == 0.1 and trial == 0
    run, nodes, events = simulate(config, size, per, regime, policy, trial, chosen, config["seed"], audit)
    run_id = f"{regime['name']}-n{size}-per{per:g}-{policy}-r{trial:02d}"
    identity = {
        "run_id": run_id, "regime": regime["name"], "fleet_size": size,
        "per": per, "payload_bytes": config["payload_bytes"], "policy": policy,
        "trial": trial, "seed": config["seed"], "git_commit": commit,
        "config_sha256": config_sha, "gateway_duty_cycle": regime["gateway_duty_cycle"],
    }
    run = {**identity, **run}
    for node in nodes:
        node["run_id"] = run_id
    for event in events:
        event["run_id"] = run_id
    return run, nodes, events


def aggregate(runs):
    groups = {}
    for row in runs:
        groups.setdefault(tuple(row[key] for key in GROUPS), []).append(row)
    result = []
    for key, rows in groups.items():
        out = dict(zip(GROUPS, key))
        out.update(trials=len(rows), deadline_s=rows[0]["deadline_s"], energy_budget_j=rows[0]["energy_budget_j"])
        for metric in METRICS:
            values = [float(r[metric]) for r in rows if r[metric] is not None]
            n = len(values)
            mean = float(np.mean(values)) if n else None
            std = float(np.std(values, ddof=1)) if n > 1 else 0.0 if n else None
            half = float(student_t.ppf(0.975, n - 1) * std / math.sqrt(n)) if n > 1 else 0.0
            lo, hi = (mean - half, mean + half) if n else (None, None)
            bounded = metric.endswith("_rate") or metric == "fleet_feasible" or "_share_" in metric or metric == "gateway_duty_budget_utilization"
            if n and bounded:
                lo, hi = max(0, lo), min(1, hi)
            out.update({f"{metric}_mean": mean, f"{metric}_std": std,
                        f"{metric}_ci95_low": lo, f"{metric}_ci95_high": hi, f"{metric}_n": n})
        result.append(out)
    return result


def benchmark_inventory():
    paths = [ROOT / "evaluation/experiment1/lora" / f"lora_update_rank_{rank}_bits_8/ds_cnn/delta_3_to_4.lrq" for rank in (2, 4, 8)]
    paths += [ROOT / "evaluation/experiment1" / name for name in (
        "quant/quant_out/ds_cnn/ds_cnn_version_3_65333_to_version_4_93333.bin",
        "full/full_out/ds_cnn/ds_cnn_version_4_93333.bin",
    )]
    return [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": digest(p)} for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/fleet_per_sweep")
    parser.add_argument("--plots-dir", type=Path, default=ROOT / "figures/plots")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--trials", type=int)
    parser.add_argument("--payload-bytes", type=int)
    parser.add_argument("--fixed-deadline", type=float, help="Override the default sqrt(N) fleet SLA")
    parser.add_argument("--skip-latex", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.trials is not None:
        config["trials"] = args.trials
    if args.payload_bytes is not None:
        config["payload_bytes"] = args.payload_bytes
    if args.fixed_deadline is not None:
        config["deadline_rule"], config["deadline_base_s"] = "fixed", args.fixed_deadline
    validate_config(config)
    args.output.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)
    serialized = json.dumps(config, sort_keys=True)
    config_sha = hashlib.sha256(serialized.encode()).hexdigest()
    (args.output / "config.resolved.json").write_text(json.dumps(config, indent=2) + "\n")
    sources = [ROOT / "scripts" / name for name in (
        "anther_model.py", "fast_lora_adapter.py", "solve_table4_constraints.py", "plot_style.py",
        "plot_fig3_datarate_schedule.py",
    )]
    sources += sorted(Path(__file__).parent.glob("*.py"))
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    # Snapshot all existing paper PDFs, including pre-existing user changes.
    old_pdfs = {str(p.relative_to(ROOT)): digest(p) for p in args.plots_dir.glob("*.pdf")
                if not p.name.startswith(("fleet_scaling_", "per_sensitivity_"))}
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    plans = {}
    for regime in config["regimes"]:
        for size in config["fleet_sizes"]:
            for per in config["pers"]:
                model = Model(config, size, per, regime["gateway_duty_cycle"])
                for policy in config["policies"]:
                    if not policy.startswith("anther"):
                        continue
                    modes = ("A", "B", "C") if policy == "anther_abc" else ("A", "C")
                    key = f"{regime['name']}|{size}|{per}|{policy}"
                    plans[key] = {str(cap): solve(model, cap, modes) for cap in (2, 3, 4, 5)}
                print(f"Planned {regime['name']} N={size} PER={per:g}", flush=True)
    planning_wall = time.perf_counter() - started
    (args.output / "solver_plans.json").write_text(json.dumps(plans, indent=2, allow_nan=False) + "\n")
    jobs = [(regime, size, per, policy, trial) for regime in config["regimes"]
            for size in config["fleet_sizes"] for per in config["pers"]
            for policy in config["policies"] for trial in range(config["trials"])]
    state = config, plans, commit, config_sha
    runs = []
    with (args.output / "raw_nodes.csv").open("w", newline="") as node_stream, \
         (args.output / "raw_runs.csv").open("w", newline="") as run_stream, \
         (args.output / "audit_events.csv").open("w", newline="") as event_stream:
        node_writer = run_writer = event_writer = None
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(state,)) as pool:
            for index, (run, nodes, events) in enumerate(pool.map(worker, jobs, chunksize=1), 1):
                if run_writer is None:
                    run_writer = csv.DictWriter(run_stream, fieldnames=list(run)); run_writer.writeheader()
                    node_writer = csv.DictWriter(node_stream, fieldnames=list(nodes[0])); node_writer.writeheader()
                run_writer.writerow(run); node_writer.writerows(nodes)
                if events:
                    if event_writer is None:
                        event_writer = csv.DictWriter(event_stream, fieldnames=list(events[0])); event_writer.writeheader()
                    event_writer.writerows(events)
                runs.append(run)
                if index % 30 == 0 or index == len(jobs):
                    print(f"Completed {index}/{len(jobs)} runs ({time.perf_counter() - started:.1f} s)", flush=True)
    summary = aggregate(runs)
    write_csv(args.output / "summary.csv", summary)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    from .plots import plot_results, latex_check
    plot_results(summary, config, args.plots_dir)
    latex = None if args.skip_latex else latex_check(args.output, args.plots_dir)
    unchanged = all(digest(ROOT / path) == expected for path, expected in old_pdfs.items())
    legacy_unchanged = all(digest(ROOT / path) == expected for path, expected in source_hashes.items() if path.startswith("scripts/"))
    if not unchanged or not legacy_unchanged:
        raise AssertionError("An existing source/PDF changed during the experiment")
    manifest = {
        "experiment": config["experiment"], "started_utc": started_utc,
        "git_commit": commit, "git_status_before": dirty, "config_sha256": config_sha,
        "source_sha256": source_hashes, "benchmark_payloads": benchmark_inventory(),
        "python": sys.version, "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "command": sys.argv, "workers": args.workers, "runs": len(runs),
        "planning_wall_s": planning_wall, "total_wall_s": time.perf_counter() - started,
        "solver_plan_evaluations": sum(p["evaluations"] for group in plans.values() for p in group.values()),
        "latex": latex, "existing_pdfs_unchanged": unchanged, "legacy_sources_unchanged": legacy_unchanged,
        "existing_pdf_sha256": old_pdfs,
        "determinism": "All fields except runtime, timestamps and invocation provenance are seeded/reproducible. Run/node CSV order is deterministic.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    make_report(args.output, summary, manifest, config)
    print(f"Finished: {len(runs)} runs. Results: {args.output}", flush=True)


def validate_config(c):
    if c["trials"] < 1 or c["payload_bytes"] < 1 or c["solver_grid_points"] < 3:
        raise ValueError("Positive trials/payload and at least three solver grid points required")
    if c["deadline_rule"] not in ("fixed", "sqrt_fleet"):
        raise ValueError("Unknown deadline rule")
    if any(not 0 <= per < 1 for per in c["pers"]) or any(n < 1 for n in c["fleet_sizes"]):
        raise ValueError("Invalid PER or fleet size")
    if set(c["policies"]) - {"static_a", "static_b", "static_c", "anther_abc", "anther_ac"}:
        raise ValueError("Unknown policy")


def make_report(output, summary, manifest, config):
    keys = ("regime", "fleet_size", "per", "policy", "trials", "deadline_s",
            "latency_p95_s_mean", "energy_per_delivered_j_mean", "feasibility_rate_mean",
            "solver_infeasible_rate_mean", "gateway_duty_budget_utilization_mean",
            "queue_delay_mean_s_mean", "time_share_A_mean", "time_share_B_mean", "time_share_C_mean")
    selected = [r for r in summary if r["per"] in (0.0, 0.1, 0.2)]
    write_csv(output / "key_results.csv", [{key: r[key] for key in keys} for r in selected])
    lines = ["# Fleet/PER sweep", "", f"Runs: {manifest['runs']}; seed: {config['seed']}; commit: `{manifest['git_commit']}`.",
             f"Wall time: {manifest['total_wall_s']:.2f} s; offline planning: {manifest['planning_wall_s']:.2f} s.",
             "", "95% Student-t intervals use independent trial means, not pooled nodes.",
             "Full tables: `summary.csv`, `summary.json`; selected columns: `key_results.csv`.", "",
             "| Regime | N | PER | Policy | P95 time (h) | Energy/delivered (J) | Feasible (%) | Solver infeasible (%) |", "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in summary:
        if r["fleet_size"] not in (1, 25, 200) or r["per"] not in (0.0, 0.2):
            continue
        inf = r["solver_infeasible_rate_mean"]
        energy = r["energy_per_delivered_j_mean"]
        energy_text = "—" if energy is None else f"{energy:.2f}"
        lines.append(f"| {r['regime']} | {r['fleet_size']} | {r['per']:.2f} | {r['policy']} | {r['latency_p95_s_mean']/3600:.3f} | {energy_text} | {100*r['feasibility_rate_mean']:.1f} | {'—' if inf is None else f'{100*inf:.1f}'} |")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
