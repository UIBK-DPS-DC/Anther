import copy
import json
import unittest
from pathlib import Path

from .model import Model, solve
from .run import aggregate, validate_config
from .simulator import simulate


def config():
    c = json.loads(Path(__file__).with_name("config.json").read_text())
    c["payload_bytes"] = 512
    return c


class FleetTests(unittest.TestCase):
    def test_intermediate_feasible_lambda_not_rejected_by_energy_at_one(self):
        class Costs:
            deadline = 8
            c = {"energy_budget_j": 8, "solver_grid_points": 17, "solver_tolerance": 0.001}

            def expected_trajectory(self, cap, lam, modes):
                return 10 - 8 * lam, 1 + 10 * lam
        plan = solve(Costs(), 5)
        self.assertFalse(plan["infeasible"])
        self.assertAlmostEqual(plan["lambda_star"], 0.25, places=3)

    def test_solver_flags_nonmonotone_feasibility_pocket(self):
        class Costs:
            deadline = 2
            c = {"energy_budget_j": 8, "solver_grid_points": 17, "solver_tolerance": 0.001}

            def expected_trajectory(self, cap, lam, modes):
                return (1 if 0.4 <= lam <= 0.6 else 10), 1 + lam
        plan = solve(Costs(), 5)
        self.assertFalse(plan["infeasible"])
        self.assertTrue(plan["nonmonotone_grid"])

    def test_expected_attempts_scale_with_one_over_success(self):
        c = config()
        a, b = Model(c, 10, 0, 0.1), Model(c, 10, 0.2, 0.1)
        ta, ea, _ = a.predict(490, "C", 5, 10)
        tb, eb, _ = b.predict(490, "C", 5, 10)
        self.assertAlmostEqual(tb / ta, 1.25)
        self.assertAlmostEqual(eb / ea, 1.25)

    def test_periodic_uplinks_must_satisfy_duty_cycle(self):
        c = config()
        c["uplink_interval_s"] = 1
        with self.assertRaisesRegex(ValueError, "duty cycle"):
            Model(c, 1, 0, 0.1)

    def test_gateway_duty_cycle_and_receive_opportunities(self):
        for policy in ("static_a", "static_b", "static_c"):
            with self.subTest(policy=policy):
                c = config()
                run, nodes, events = simulate(c, 8, 0, c["regimes"][0], policy, 0, {}, c["seed"], True)
                self.assertEqual(run["delivery_success_rate"], 1)
                self.assertEqual(run["data_losses"], 0)
                self.assertLessEqual(run["gateway_duty_budget_utilization"], 1 + 1e-12)
                for event in events:
                    self.assertGreaterEqual(event["start_s"] + 1e-8, event["previous_gateway_free_s"])
                    self.assertAlmostEqual(event["next_gateway_free_s"] - event["start_s"],
                                           event["airtime_s"] / event["data_duty_cycle"])
                    node = nodes[event["node_id"]]
                    if event["class"] == "B":
                        quotient = (event["start_s"] - node["ping_phase_s"]) / 7.68
                        self.assertAlmostEqual(quotient, round(quotient), places=6)
                for node in nodes:
                    self.assertAlmostEqual(sum(node[f"time_share_{m}"] for m in "ABC"), 1)
                    self.assertAlmostEqual(sum(node[f"fragment_share_{m}"] for m in "ABC"), 1)

    def test_seeded_simulations_repeat_except_runtime(self):
        c = config()
        first = simulate(c, 5, 0.2, c["regimes"][0], "static_c", 1, {}, c["seed"], True)
        second = simulate(c, 5, 0.2, c["regimes"][0], "static_c", 1, {}, c["seed"], True)
        for run in (first[0], second[0]):
            run.pop("run_wall_s"); run.pop("solver_lookup_runtime_s")
        self.assertEqual(first, second)
        self.assertGreater(first[0]["data_losses"], 0)

    def test_continuous_receive_energy_grows_under_contention(self):
        c = config()
        one = simulate(c, 1, 0, c["regimes"][0], "static_c", 0, {}, c["seed"])[0]
        fleet = simulate(c, 10, 0, c["regimes"][0], "static_c", 0, {}, c["seed"])[0]
        self.assertGreater(fleet["energy_mean_j"], one["energy_mean_j"])
        self.assertGreater(fleet["queue_delay_mean_s"], one["queue_delay_mean_s"])

    def test_horizon_does_not_report_unfinished_updates_as_success(self):
        c = config(); c["horizon_s"] = 2
        run, nodes, _ = simulate(c, 10, 0, c["regimes"][0], "static_c", 0, {}, c["seed"])
        self.assertEqual(run["delivery_success_rate"], 0)
        self.assertEqual(run["feasibility_rate"], 0)
        self.assertIsNone(run["energy_per_delivered_j"])
        self.assertTrue(all(n["completion_s"] is None for n in nodes))

    def test_invalid_per_rejected(self):
        c = config(); c["pers"] = [1]
        with self.assertRaises(ValueError):
            validate_config(c)

    def test_aggregation_does_not_pool_correlated_nodes(self):
        c = config()
        runs = [simulate(c, 5, 0.1, c["regimes"][0], "static_c", trial, {}, c["seed"])[0] for trial in range(10)]
        for run in runs:
            run.update(regime="nominal", fleet_size=5, per=0.1, payload_bytes=512, policy="static_c")
        row = aggregate(runs)[0]
        self.assertEqual(row["trials"], 10)
        self.assertEqual(row["latency_mean_s_n"], 10)
        self.assertGreater(row["latency_mean_s_std"], 0)


if __name__ == "__main__":
    unittest.main()
