"""Audit saved results; optionally recreate figures and the IEEEtran smoke test."""

import argparse
import csv
import json
import math
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np

from .model import ROOT
from .run import digest


def compare_scientific_results(first, second):
    first, second = Path(first), Path(second)
    ignored = {
        "raw_runs.csv": {"run_wall_s", "solver_lookup_runtime_s"},
        "raw_nodes.csv": {"solver_reference_runtime_s"},
    }
    counts = {}
    for filename, excluded in ignored.items():
        count = 0
        with (first / filename).open() as a, (second / filename).open() as b:
            for left, right in zip_longest(csv.DictReader(a), csv.DictReader(b)):
                assert left is not None and right is not None, filename
                for key in excluded:
                    left.pop(key); right.pop(key)
                assert left == right, (filename, left.get("run_id"), count)
                count += 1
        counts[filename] = count
    assert digest(first / "audit_events.csv") == digest(second / "audit_events.csv")
    a = json.loads((first / "summary.json").read_text())
    b = json.loads((second / "summary.json").read_text())
    for rows in (a, b):
        for row in rows:
            for key in list(row):
                if key.startswith(("run_wall_s_", "solver_lookup_runtime_s_")):
                    del row[key]
    assert a == b
    return {"passed": True, "comparison_directory": str(second),
            "matching_rows": counts, "matching_summary_groups": len(a),
            "audit_events_byte_identical": True,
            "excluded_fields": ignored_to_json(ignored)}


def ignored_to_json(ignored):
    return {name: sorted(fields) for name, fields in ignored.items()}


def verify(output, compare=None):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    config = json.loads((output / "config.resolved.json").read_text())
    with (output / "raw_runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    expected = len(config["fleet_sizes"]) * len(config["pers"]) * len(config["regimes"]) * len(config["policies"]) * config["trials"]
    assert len(runs) == expected == manifest["runs"]
    assert len({r["run_id"] for r in runs}) == expected
    lookup = {r["run_id"]: r for r in runs}
    node_count = 0
    completed = 0
    with (output / "raw_nodes.csv").open() as stream:
        for run_id, iterator in groupby(csv.DictReader(stream), key=lambda r: r["run_id"]):
            nodes = list(iterator)
            run = lookup[run_id]
            assert len(nodes) == int(run["fleet_size"])
            assert math.isclose(sum(float(n["energy_j"]) for n in nodes), float(run["energy_total_j"]), rel_tol=1e-10)
            for node in nodes:
                assert float(node["energy_j"]) >= 0
                assert math.isclose(sum(float(node[f"time_share_{m}"]) for m in "ABC"), 1, abs_tol=1e-9)
                if node["completed"] == "True":
                    assert node["completion_s"] and node["remaining_bytes"] == "0"
                    assert math.isclose(sum(float(node[f"fragment_share_{m}"]) for m in "ABC"), 1, abs_tol=1e-9)
                    completed += 1
                else:
                    assert node["completion_s"] == "" and node["feasible"] == "False"
                if node["feasible"] == "True":
                    assert float(node["completion_s"]) <= float(run["deadline_s"])
                    assert float(node["energy_j"]) <= float(run["energy_budget_j"])
            restricted = [float(n["restricted_completion_s"]) for n in nodes]
            assert math.isclose(float(np.percentile(restricted, 95)), float(run["latency_p95_s"]), rel_tol=1e-10)
            node_count += len(nodes)
    events = 0
    with (output / "audit_events.csv").open() as stream:
        for row in csv.DictReader(stream):
            start, finish = float(row["start_s"]), float(row["end_s"])
            air = float(row["airtime_s"])
            assert start + 1e-8 >= float(row["previous_gateway_free_s"])
            assert math.isclose(finish - start, air, rel_tol=1e-8, abs_tol=1e-8)
            assert math.isclose(float(row["next_gateway_free_s"]) - start,
                                air / float(row["data_duty_cycle"]), rel_tol=1e-8)
            events += 1
    assert all(digest(ROOT / name) == sha for name, sha in manifest["existing_pdf_sha256"].items())
    assert all(digest(ROOT / name) == sha for name, sha in manifest["source_sha256"].items())
    summary = json.loads((output / "summary.json").read_text())
    assert all(row["trials"] == config["trials"] for row in summary)
    assert all(row["latency_mean_s_n"] == config["trials"] for row in summary)
    assert manifest["latex"] is None or manifest["latex"]["passed"]
    report = {"passed": True, "runs": len(runs), "nodes": node_count,
              "delivered_nodes": completed, "audited_transmissions": events,
              "legacy_sources_and_pdfs_unchanged": True,
              "verifier_sha256": digest(__file__)}
    if compare is not None:
        report["reproducibility"] = compare_scientific_results(output, compare)
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fleet_per_sweep")
    parser.add_argument("--plots-dir", type=Path, default=ROOT / "figures/plots")
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--compare", type=Path, help="Compare every scientific CSV field with a repeated sweep")
    args = parser.parse_args()
    if args.replot:
        from .plots import plot_results, latex_check
        config = json.loads((args.output / "config.resolved.json").read_text())
        summary = json.loads((args.output / "summary.json").read_text())
        plot_results(summary, config, args.plots_dir)
        latex_check(args.output, args.plots_dir)
    verify(args.output, args.compare)


if __name__ == "__main__":
    main()
