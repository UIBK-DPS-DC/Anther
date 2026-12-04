"""Read-only reuse of PHY/ADR/link helpers; new contention-aware cost adapter."""

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from anther_model import DR_PARAMS, adr_schedule_dr, lora_toa  # noqa: E402
from fast_lora_adapter import DEFAULT_SENSITIVITY_DBM, compute_rss_matrix  # noqa: E402


class Model:
    def __init__(self, config, fleet_size, per, gateway_duty):
        self.c = config
        self.n = fleet_size
        self.per = per
        self.success = 1.0 - per
        self.p = config["power_w"]
        self.ping = 2 ** config["ping_periodicity_k"] * 0.96
        self.beacon_air = float(lora_toa(config["beacon_phy_bytes"], config["beacon_sf"]))
        # Reserve the same beacon airtime in every policy, once per gateway,
        # not once per Class B node. This is an average capacity reservation.
        self.data_duty = gateway_duty - self.beacon_air / config["beacon_period_s"]
        if not 0 < self.data_duty < 1:
            raise ValueError("Gateway budget is too small for the beacon reservation")
        self.deadline = config["deadline_base_s"] * (
            math.sqrt(fleet_size) if config["deadline_rule"] == "sqrt_fleet" else 1.0
        )
        self.ul_air = {
            dr: float(lora_toa(config["uplink_app_bytes"] + config["lorawan_overhead_bytes"], p["SF"]))
            for dr, p in DR_PARAMS.items()
        }
        if max(self.ul_air.values()) / config["uplink_duty_cycle"] > config["uplink_interval_s"]:
            raise ValueError("Periodic uplinks violate the configured device duty cycle")
        self._air = {}

    def dr(self, now, cap):
        return min(cap, adr_schedule_dr(now))

    def chunk(self, remaining, mode, dr):
        mtu = DR_PARAMS[dr]["MTU"] if mode == "A" else 51
        return min(remaining, mtu - self.c["fragment_header_bytes"])

    def air(self, chunk, mode, dr, control=False):
        sf = DR_PARAMS[dr]["SF"] if mode == "A" else 12
        size = self.c["control_app_bytes"] if control else chunk + self.c["fragment_header_bytes"]
        size = math.ceil(size + self.c["lorawan_overhead_bytes"])
        key = sf, size
        if key not in self._air:
            self._air[key] = float(lora_toa(size, sf))
        return self._air[key]

    def predict(self, remaining, mode, dr, active):
        """Fluid equal-share estimate, not a replacement for the gateway queue.

        A predicts RX1 opportunities on a 60-s grid; B predicts ping-slot grids;
        C is continuously awake. All PER costs use n/(1-PER), without foreseeing
        the Monte Carlo loss stream. Framing is included in PHY airtime.
        """
        chunk = self.chunk(remaining, mode, dr)
        attempts = math.ceil(remaining / chunk) / self.success
        air = self.air(chunk, mode, dr)
        share = active * air / self.data_duty
        c, p = self.c, self.p
        if mode == "A":
            # Under the experiment's FCFS queue, other A requests can block
            # the head until RX1. Random report phases add half an interval
            # per other request in a homogeneous prediction.
            hol = (active - 1) * c["uplink_interval_s"] / 2
            interval = c["uplink_interval_s"] * max(1, math.ceil((share + hol) / c["uplink_interval_s"]))
            duration = attempts * interval
            report_energy = (p["P_tx"] - p["P_sleep"]) * self.ul_air[dr]
            report_energy += (p["P_idle"] - p["P_sleep"]) * (c["rx1_delay_s"] + c["tx_overhead_s"])
            report_energy += (p["P_rx"] - p["P_sleep"]) * c["rx_window_s"]
            energy = p["P_sleep"] * duration + duration / c["uplink_interval_s"] * report_energy
            energy += attempts * ((p["P_rx"] - p["P_sleep"]) * air + p["P_idle"] * c["rx_overhead_s"])
        elif mode == "B":
            hol = (active - 1) * self.ping / 2
            interval = self.ping * math.ceil(max(self.ping, share + hol) / self.ping)
            duration = attempts * interval
            receive = attempts * air + duration / self.ping * c["ping_receive_s"]
            receive += duration / c["beacon_period_s"] * c["beacon_receive_s"]
            energy = p["P_sleep"] * duration + (p["P_rx"] - p["P_sleep"]) * receive
        else:
            interval = max(c["minimum_stream_interval_s"], share)
            duration = attempts * interval
            energy = p["P_rx"] * duration
            energy += duration / c["uplink_interval_s"] * (p["P_tx"] - p["P_rx"]) * self.ul_air[dr]
        return duration, energy, interval

    def choose(self, remaining, now, cap, active, lam, current, modes, last_switch=-math.inf):
        dr = self.dr(now, cap)
        costs = {mode: self.predict(remaining, mode, dr, active) for mode in modes}
        scores = {}
        for mode, (duration, energy, _) in costs.items():
            if mode != current:
                control_air = self.air(0, current, dr, control=True) / self.success
                duration += active * control_air / self.data_duty
                energy += self.p["P_rx"] * control_air
                if mode == "B":
                    duration += self.c["beacon_period_s"] / 2
            scores[mode] = -(1 - lam) * math.log(max(energy, 1e-15)) - lam * math.log(max(duration, 1e-15))
        best = max(modes, key=lambda mode: scores[mode])
        if current in scores and best != current:
            if now - last_switch < self.c["minimum_dwell_s"]:
                return current
            if scores[best] <= scores[current] + math.log1p(self.c["utility_hysteresis"]):
                return current
        return best

    def expected_trajectory(self, cap, lam, modes):
        remaining = float(self.c["payload_bytes"])
        elapsed = energy = 0.0
        current, last_switch = "A", -math.inf
        # Floating expected progress realizes n_eff = n/(1-PER); no losses drawn.
        while remaining > 1e-7:
            dr = self.dr(elapsed, cap)
            best = self.choose(remaining, elapsed, cap, self.n, lam, current, modes, last_switch)
            if best != current:
                control_air = self.air(0, current, dr, control=True) / self.success
                delay = self.n * control_air / self.data_duty
                energy += (self.p["P_rx"] if current == "C" else self.p["P_sleep"]) * delay
                energy += self.p["P_rx"] * control_air
                elapsed += delay
                if best == "B":
                    elapsed += self.c["beacon_period_s"] / 2
                    energy += self.p["P_sleep"] * self.c["beacon_period_s"] / 2
                current, last_switch = best, elapsed
            chunk = self.chunk(remaining, current, dr)
            _, predicted_energy, interval = self.predict(remaining, current, dr, self.n)
            attempts = math.ceil(remaining / chunk) / self.success
            if remaining <= chunk + 1e-7:
                # Finish a partial final packet with its expected geometric
                # attempt count; do not repeatedly shrink fractional bytes.
                elapsed += interval / self.success
                energy += predicted_energy / attempts / self.success
                remaining = 0.0
            else:
                elapsed += interval
                energy += predicted_energy / attempts
                remaining -= chunk * self.success
            if elapsed > self.c["horizon_s"] * 2:
                break
        return float(elapsed), float(energy)


def solve(model, cap, modes=("A", "B", "C")):
    """Guarded bisection; preserve nonmonotone candidates rather than assuming.

    Search all coarse-grid feasible pockets and refine each transition into
    feasibility. Select minimum predicted energy among evaluated feasible points.
    This is a predictive lambda search, not a proof of global optimality.
    """
    begin = time.perf_counter()
    evaluated = {}

    def evaluate(lam):
        lam = float(lam)
        if lam not in evaluated:
            evaluated[lam] = model.expected_trajectory(cap, lam, modes)
        return evaluated[lam]

    def feasible(lam):
        duration, energy = evaluate(lam)
        return duration <= model.deadline and energy <= model.c["energy_budget_j"]

    grid = np.linspace(0, 1, model.c["solver_grid_points"])
    flags = [feasible(lam) for lam in grid]
    for left, right, left_ok, right_ok in zip(grid[:-1], grid[1:], flags[:-1], flags[1:]):
        if left_ok == right_ok:
            continue
        lo, hi = float(left), float(right)
        while hi - lo > model.c["solver_tolerance"]:
            mid = (lo + hi) / 2
            if feasible(mid) == left_ok:
                lo = mid
            else:
                hi = mid
    candidates = [lam for lam in evaluated if feasible(lam)]
    infeasible = not candidates
    # A declared-infeasible plan conserves energy; delivery is still attempted
    # and its actual feasibility is measured separately (never silently dropped).
    chosen = min(candidates or evaluated, key=lambda lam: (evaluate(lam)[1], lam))
    values = [evaluate(lam) for lam in grid]
    nonmonotone = any(b[0] > a[0] + 1e-6 or b[1] < a[1] - 1e-6 for a, b in zip(values, values[1:]))
    return {
        "lambda_star": float(chosen), "infeasible": infeasible,
        "predicted_t_s": evaluate(chosen)[0], "predicted_e_j": evaluate(chosen)[1],
        "nonmonotone_grid": nonmonotone, "evaluations": len(evaluated),
        "runtime_s": time.perf_counter() - begin,
    }


def sample_nodes(config, seed, size):
    rng = np.random.default_rng(seed)
    radii = config["area_radius_m"] * np.sqrt(rng.uniform(0.01, 1, size))
    angles = rng.uniform(0, 2 * np.pi, size)
    positions = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    rss = compute_rss_matrix(positions, np.zeros((1, 2)), config["tx_power_dbm"])[:, 0]
    rss += rng.normal(0, config["shadow_sigma_db"], size)
    caps = np.full(size, 2, dtype=int)
    for dr in (3, 4, 5):
        caps[rss >= DEFAULT_SENSITIVITY_DBM[DR_PARAMS[dr]["SF"]]] = dr
    ping = 2 ** config["ping_periodicity_k"] * 0.96
    return positions, rss, caps, rng.uniform(0, config["uplink_interval_s"], size), rng.uniform(0, ping, size)
