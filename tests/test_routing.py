"""Unit tests for spatial reasoning and road-network accessibility routing."""

import unittest

from app.routing import evaluate_accessibility


class TestRouting(unittest.TestCase):
    """Verify Dijkstra road routing, obstruction avoidance, and cut-off detection."""

    def setUp(self) -> None:
        self.nodes = [
            {"id": "D", "name": "Depot", "lat": 17.000, "lon": 81.000},
            {"id": "A", "name": "Node A", "lat": 17.005, "lon": 81.000},
            {"id": "B", "name": "Node B", "lat": 17.005, "lon": 81.005},
            {"id": "C", "name": "Isolated", "lat": 17.010, "lon": 81.010},
        ]
        self.depots = [{"id": "DEP1", "name": "NDRF Base", "lat": 17.000, "lon": 81.000}]
        self.facilities = [
            {"id": "H1", "name": "General Hospital", "type": "hospital", "status": "operational", "lat": 17.002, "lon": 81.002},
            {"id": "S1", "name": "Relief School", "type": "shelter", "status": "operational", "lat": 17.004, "lon": 81.001},
        ]

    def test_passable_route_avoids_blocked_edge(self) -> None:
        edges = [
            {"id": "E1", "name": "Flooded Bridge", "from_node": "D", "to_node": "B", "status": "blocked", "speed_kmh": 0},
            {"id": "E2", "name": "Safe Spur 1", "from_node": "D", "to_node": "A", "status": "passable", "speed_kmh": 40},
            {"id": "E3", "name": "Safe Spur 2", "from_node": "A", "to_node": "B", "status": "passable", "speed_kmh": 40},
        ]
        res = evaluate_accessibility(17.005, 81.005, self.depots, self.facilities, {"nodes": self.nodes, "edges": edges})
        self.assertEqual(res["accessibility_status"], "PASSABLE")
        self.assertNotIn("E1", res["recommended_route"]["edge_ids"])
        self.assertEqual(res["recommended_route"]["edge_ids"], ["E2", "E3"])

    def test_restricted_corridor_detected(self) -> None:
        edges = [
            {"id": "E1", "name": "Muddy Causeway", "from_node": "D", "to_node": "A", "status": "restricted", "speed_kmh": 12},
        ]
        res = evaluate_accessibility(17.005, 81.000, self.depots, self.facilities, {"nodes": self.nodes, "edges": edges})
        self.assertEqual(res["accessibility_status"], "RESTRICTED")
        self.assertEqual(res["access_mode"], "HIGH_CLEARANCE_4X4_OR_BOAT")

    def test_cutoff_sector_recommends_airlift_or_boat(self) -> None:
        edges = [
            {"id": "E1", "name": "Broken Highway", "from_node": "D", "to_node": "C", "status": "blocked", "speed_kmh": 0},
        ]
        res = evaluate_accessibility(17.010, 81.010, self.depots, self.facilities, {"nodes": self.nodes, "edges": edges})
        self.assertEqual(res["accessibility_status"], "CUT_OFF")
        self.assertEqual(res["access_mode"], "BOAT_OR_HELICOPTER_ONLY")
        self.assertIsNotNone(res["nearest_hospital"])


if __name__ == "__main__":
    unittest.main()
