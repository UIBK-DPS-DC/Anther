"""Unicast FCFS gateway, receive opportunities, energy accounting and ARQ.

There is one outstanding request per device. FCFS can exhibit head-of-line
blocking when its oldest request awaits RX1 or a ping slot; it is deliberately
not an optimal gateway scheduler. All policies use this same scheduler.
"""

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .model import Model, sample_nodes


@dataclass
class Node:
    id: int
    cap: int
    phase: float
    ping_phase: float
    remaining: int
    rng_data: object
    rng_control: object
    mode: str = "A"
    target: str = "A"
    kind: str = "data"
    enqueued: float = 0.0
    last_time: float = 0.0
    last_switch: float = -math.inf
    last_attempt_start: float = -math.inf
    done_time: float | None = None
    failure: str = ""
    retry_count: int = 0
    energy: float = 0.0
    attempts: int = 0
    losses: int = 0
    controls: int = 0
    control_losses: int = 0
    switches: int = 0
    queue_s: float = 0.0
    queue_gateway_s: float = 0.0
    intervals_s: float = 0.0
    intervals_count: int = 0
    time_class: dict = field(default_factory=lambda: dict.fromkeys("ABC", 0.0))
    fragments: dict = field(default_factory=lambda: dict.fromkeys("ABC", 0))
    attempt_class: dict = field(default_factory=lambda: dict.fromkeys("ABC", 0))
    ul_prefix_a: object = None
    ul_prefix_c: object = None


def _prefix_total(prefix, count):
    count = max(0, count)
    cycles, rest = divmod(count, 60)
    return cycles * prefix[-1] + prefix[rest]


def _prepare_uplinks(node, model):
    # Exogenous ADR repeats hourly, with one health report per minute. Prefix
    # sums integrate arbitrary multi-day queue waits without per-second stepping.
    c, p = model.c, model.p
    if c["uplink_interval_s"] != 60:
        raise ValueError("This hourly prefix implementation requires 60-s reporting")
    a, continuous = [0.0], [0.0]
    for k in range(60):
        air = model.ul_air[model.dr(node.phase + k * 60, node.cap)]
        a.append(a[-1] + (p["P_tx"] - p["P_sleep"]) * air
                 + (p["P_idle"] - p["P_sleep"]) * (c["rx1_delay_s"] + c["tx_overhead_s"])
                 + (p["P_rx"] - p["P_sleep"]) * c["rx_window_s"])
        continuous.append(continuous[-1] + (p["P_tx"] - p["P_rx"]) * air)
    node.ul_prefix_a, node.ul_prefix_c = a, continuous


def account(node, until, model):
    if until < node.last_time - 1e-8:
        raise AssertionError("Simulation clock went backwards")
    c, p = model.c, model.p
    dt = until - node.last_time
    node.time_class[node.mode] += dt
    baseline = p["P_rx"] if node.mode == "C" else p["P_sleep"]
    node.energy += baseline * dt
    if node.mode in ("A", "C"):
        before = max(0, math.floor((node.last_time - node.phase) / 60) + 1)
        after = max(0, math.floor((until - node.phase) / 60) + 1)
        prefix = node.ul_prefix_a if node.mode == "A" else node.ul_prefix_c
        node.energy += _prefix_total(prefix, after) - _prefix_total(prefix, before)
    elif node.mode == "B":
        pings = math.floor((until - node.ping_phase) / model.ping) - math.floor((node.last_time - node.ping_phase) / model.ping)
        beacons = math.floor(until / c["beacon_period_s"]) - math.floor(node.last_time / c["beacon_period_s"])
        receive = pings * c["ping_receive_s"] + beacons * c["beacon_receive_s"]
        node.energy += (p["P_rx"] - p["P_sleep"]) * receive
    node.last_time = until


def next_opportunity(node, earliest, model):
    if node.mode == "A":
        k = max(0, math.floor((earliest - node.phase) / 60))
        while True:
            uplink = node.phase + 60 * k
            dr = model.dr(uplink, node.cap)
            ready = uplink + model.c["tx_overhead_s"] + model.ul_air[dr] + model.c["rx1_delay_s"]
            if ready + 1e-8 >= earliest:
                return ready, dr
            k += 1
    if node.mode == "B":
        slot = max(0, math.ceil((earliest - node.ping_phase - 1e-8) / model.ping))
        ready = node.ping_phase + slot * model.ping
        return ready, model.dr(ready, node.cap)
    return earliest, model.dr(earliest, node.cap)


def simulate(config, fleet_size, per, regime, policy, trial, plans, seed, audit=False):
    begin = time.perf_counter()
    model = Model(config, fleet_size, per, regime["gateway_duty_cycle"])
    node_seed = seed + trial * 1000003
    loss_seed = seed + trial * 2000003 + 1
    positions, rss, caps, phases, ping_phases = sample_nodes(config, node_seed, fleet_size)
    modes = ("A", "B", "C") if policy == "anther_abc" else ("A", "C")
    lookup_begin = time.perf_counter()
    node_plans = [plans[str(int(cap))] if policy.startswith("anther") else None for cap in caps]
    lookup_s = time.perf_counter() - lookup_begin
    nodes = []
    queue = []
    ticket = 0
    for i in range(fleet_size):
        streams = np.random.SeedSequence([loss_seed, i]).spawn(2)
        node = Node(i, int(caps[i]), float(phases[i]), float(ping_phases[i]), config["payload_bytes"],
                    np.random.default_rng(streams[0]), np.random.default_rng(streams[1]))
        _prepare_uplinks(node, model)
        nodes.append(node)
    # Random initial tie ordering is shared by policies for this trial.
    order = np.random.default_rng(node_seed + 2).permutation(fleet_size)

    def enqueue(node, now, active):
        nonlocal ticket
        if policy.startswith("static"):
            target = policy[-1].upper()
        else:
            target = model.choose(node.remaining, now, node.cap, active,
                                  node_plans[node.id]["lambda_star"], node.mode, modes, node.last_switch)
        node.target = target
        node.kind = "control" if target != node.mode else "data"
        node.enqueued = now
        heapq.heappush(queue, (now, ticket, node.id))
        ticket += 1

    for i in order:
        enqueue(nodes[int(i)], 0.0, fleet_size)
    active = fleet_size
    gateway_free = gateway_air = 0.0
    waits, events = [], []
    data_attempts = data_losses = control_attempts = 0
    horizon = config["horizon_s"]
    while queue:
        _, _, i = heapq.heappop(queue)
        node = nodes[i]
        available = max(node.enqueued, gateway_free)
        start, dr = next_opportunity(node, available, model)
        control = node.kind == "control"
        chunk = 0 if control else model.chunk(node.remaining, node.mode, dr)
        air = model.air(chunk, node.mode, dr, control=control)
        finish = start + air
        if finish > horizon:
            break
        account(node, start, model)
        account(node, finish, model)
        # Replace the sleeping baseline during actual downlink reception.
        if node.mode != "C":
            node.energy += (model.p["P_rx"] - model.p["P_sleep"]) * air
        node.energy += model.p["P_idle"] * config["rx_overhead_s"]
        wait = start - node.enqueued
        node.queue_s += wait
        node.queue_gateway_s += max(0, gateway_free - node.enqueued)
        waits.append(wait)
        previous_free = gateway_free
        gateway_air += air
        gateway_free = start + air / model.data_duty
        delivered = float((node.rng_control if control else node.rng_data).random()) >= per
        if control:
            control_attempts += 1
            node.controls += 1
            node.control_losses += not delivered
        else:
            data_attempts += 1
            data_losses += not delivered
            node.attempts += 1
            node.losses += not delivered
            node.attempt_class[node.mode] += 1
            if math.isfinite(node.last_attempt_start):
                node.intervals_s += start - node.last_attempt_start
                node.intervals_count += 1
            node.last_attempt_start = start
        if audit:
            events.append({
                "node_id": i, "class": node.mode, "kind": node.kind,
                "enqueue_s": node.enqueued, "start_s": start, "end_s": finish,
                "airtime_s": air, "previous_gateway_free_s": previous_free,
                "next_gateway_free_s": gateway_free, "data_duty_cycle": model.data_duty,
                "payload_bytes": chunk, "delivered": delivered,
            })
        if not delivered:
            node.retry_count += 1
            if node.retry_count >= config["max_attempts_per_fragment"]:
                node.failure, node.done_time = "retry_limit", finish
                active -= 1
                continue
            # Retransmit the same byte offset; a changed ADR can require a
            # smaller legal fragment on the next attempt. No successful bytes
            # are credited for a lost packet.
            node.enqueued = finish + (config["minimum_stream_interval_s"] if node.mode == "C" else 0)
            heapq.heappush(queue, (node.enqueued, ticket, i))
            ticket += 1
            continue
        node.retry_count = 0
        if control:
            node.mode, node.last_switch = node.target, finish
            node.switches += 1
            ready = finish
            if node.mode == "B":
                ready = math.ceil(finish / config["beacon_period_s"]) * config["beacon_period_s"]
            # After a successful directive, deliver a data fragment before
            # reconsidering the class (avoid consecutive opposing controls).
            node.kind, node.enqueued = "data", ready
            heapq.heappush(queue, (ready, ticket, i))
            ticket += 1
        else:
            node.fragments[node.mode] += 1
            node.remaining -= chunk
            if node.remaining == 0:
                node.done_time = finish
                active -= 1
            else:
                ready = finish + (config["minimum_stream_interval_s"] if node.mode == "C" else 0)
                enqueue(node, ready, active)
    for node in nodes:
        if node.done_time is None:
            account(node, horizon, model)
            node.done_time, node.failure = horizon, "horizon"

    rows = []
    for node in nodes:
        completed = not node.failure and node.remaining == 0
        plan = node_plans[node.id]
        total_fragments = sum(node.fragments.values())
        total_time = sum(node.time_class.values())
        row = {
            "node_id": node.id, "x_m": float(positions[node.id, 0]), "y_m": float(positions[node.id, 1]),
            "rss_dbm": float(rss[node.id]), "dr_cap": node.cap,
            "below_dr2_sensitivity": bool(rss[node.id] < -132),
            "ul_phase_s": node.phase, "ping_phase_s": node.ping_phase,
            "completed": completed, "failure": node.failure,
            "completion_s": node.done_time if completed else None,
            "restricted_completion_s": node.done_time if completed else horizon,
            "observed_duration_s": node.done_time, "energy_j": node.energy,
            "deadline_met": completed and node.done_time <= model.deadline,
            "budget_met": node.energy <= config["energy_budget_j"],
            "feasible": completed and node.done_time <= model.deadline and node.energy <= config["energy_budget_j"],
            "lambda_star": plan["lambda_star"] if plan else None,
            "solver_infeasible": plan["infeasible"] if plan else None,
            "solver_nonmonotone": plan["nonmonotone_grid"] if plan else None,
            "solver_reference_runtime_s": plan["runtime_s"] if plan else 0.0,
            "data_attempts": node.attempts, "data_losses": node.losses,
            "control_attempts": node.controls, "control_losses": node.control_losses,
            "switches": node.switches,
            "mean_queue_delay_s": node.queue_s / max(1, node.attempts + node.controls),
            "mean_gateway_backlog_s": node.queue_gateway_s / max(1, node.attempts + node.controls),
            "mean_inter_fragment_s": node.intervals_s / max(1, node.intervals_count),
            "remaining_bytes": node.remaining,
        }
        for mode in "ABC":
            row[f"fragments_{mode}"] = node.fragments[mode]
            row[f"attempts_{mode}"] = node.attempt_class[mode]
            row[f"time_{mode}_s"] = node.time_class[mode]
            row[f"fragment_share_{mode}"] = node.fragments[mode] / max(1, total_fragments)
            row[f"time_share_{mode}"] = node.time_class[mode] / max(1e-15, total_time)
        rows.append(row)
    completion = [r["restricted_completion_s"] for r in rows]
    delivered_count = sum(r["completed"] for r in rows)
    feasible_count = sum(r["feasible"] for r in rows)
    total_energy = sum(r["energy_j"] for r in rows)
    accounting_horizon = max(gateway_free, max(r["observed_duration_s"] for r in rows))
    run = {
        "node_seed": node_seed, "loss_seed": loss_seed,
        "deadline_s": model.deadline, "energy_budget_j": config["energy_budget_j"],
        "latency_mean_s": float(np.mean(completion)), "latency_p95_s": float(np.percentile(completion, 95)),
        "fleet_completion_s": float(max(completion)),
        "energy_mean_j": total_energy / fleet_size, "energy_total_j": total_energy,
        "energy_per_delivered_j": total_energy / delivered_count if delivered_count else None,
        "energy_per_feasible_j": total_energy / feasible_count if feasible_count else None,
        "delivery_success_rate": delivered_count / fleet_size,
        "deadline_rate": sum(r["deadline_met"] for r in rows) / fleet_size,
        "budget_rate": sum(r["budget_met"] for r in rows) / fleet_size,
        "feasibility_rate": feasible_count / fleet_size,
        "fleet_feasible": feasible_count == fleet_size,
        "solver_infeasible_rate": sum(bool(r["solver_infeasible"]) for r in rows) / fleet_size if policy.startswith("anther") else None,
        "solver_nonmonotone_rate": sum(bool(r["solver_nonmonotone"]) for r in rows) / fleet_size if policy.startswith("anther") else None,
        "lambda_mean": float(np.mean([r["lambda_star"] for r in rows])) if policy.startswith("anther") else None,
        "gateway_data_airtime_s": gateway_air,
        "gateway_accounting_horizon_s": accounting_horizon,
        "gateway_airtime_fraction": gateway_air / accounting_horizon,
        "gateway_duty_budget_utilization": gateway_air / accounting_horizon / model.data_duty,
        "gateway_data_duty_cycle": model.data_duty,
        "queue_delay_mean_s": float(np.mean(waits)) if waits else None,
        "queue_delay_p95_s": float(np.percentile(waits, 95)) if waits else None,
        "inter_fragment_mean_s": float(np.mean([r["mean_inter_fragment_s"] for r in rows])),
        "data_attempts": data_attempts, "data_losses": data_losses, "control_attempts": control_attempts,
        "realized_per": data_losses / max(1, data_attempts),
        "switches_mean": float(np.mean([r["switches"] for r in rows])),
        "solver_lookup_runtime_s": lookup_s,
        "run_wall_s": time.perf_counter() - begin,
    }
    for mode in "ABC":
        run[f"fragment_share_{mode}"] = sum(r[f"fragments_{mode}"] for r in rows) / max(1, sum(sum(n.fragments.values()) for n in nodes))
        run[f"time_share_{mode}"] = sum(r[f"time_{mode}_s"] for r in rows) / sum(r["observed_duration_s"] for r in rows)
    return run, rows, events
