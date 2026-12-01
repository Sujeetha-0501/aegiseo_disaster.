"""Integration tests for the 5-agent collaborative disaster response pipeline."""

import unittest

from app.agents import run_agentic_pipeline
from app.datasets import get_all_scenarios, get_scenario
from app.models import ResourcePool


class TestAgenticPipeline(unittest.TestCase):
    """Verify multi-agent handoffs, priority ranking, and constrained allocation."""

    def test_five_agents_execute_and_produce_ordered_deployments(self) -> None:
        for sid, scenario in get_all_scenarios().items():
            res = run_agentic_pipeline(scenario)
            self.assertEqual(len(res["agent_trace"]), 5, msg=f"Missing agent trace in {sid}")
            ranks = [d["rank"] for d in res["deployments"]]
            self.assertEqual(ranks, list(range(1, len(ranks) + 1)))
            scores = [s["urgency_score"] for s in res["ranked_sectors"]]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_resource_pool_constraints_never_exceeded(self) -> None:
        scenario = get_scenario("godavari_flood")
        assert scenario is not None
        pool = ResourcePool(rescue_teams=2, boats=1, ambulances=1, helicopters=1, medical_kits=3)
        res = run_agentic_pipeline(scenario, resources=pool)

        used_teams = sum(d["allocated_assets"]["rescue_teams"] for d in res["deployments"])
        used_boats = sum(d["allocated_assets"]["boats"] for d in res["deployments"])
        used_amb = sum(d["allocated_assets"]["ambulances"] for d in res["deployments"])
        used_heli = sum(d["allocated_assets"]["helicopters"] for d in res["deployments"])
        used_kits = sum(d["allocated_assets"]["medical_kits"] for d in res["deployments"])

        self.assertLessEqual(used_teams, 2)
        self.assertLessEqual(used_boats, 1)
        self.assertLessEqual(used_amb, 1)
        self.assertLessEqual(used_heli, 1)
        self.assertLessEqual(used_kits, 3)

    def test_confidence_threshold_filters_lower_confidence_detections(self) -> None:
        scenario = get_scenario("godavari_flood")
        assert scenario is not None
        low = run_agentic_pipeline(scenario, conf_threshold=0.50)
        high = run_agentic_pipeline(scenario, conf_threshold=0.95)
        self.assertGreaterEqual(len(low["georef_records"]), len(high["georef_records"]))


if __name__ == "__main__":
    unittest.main()
