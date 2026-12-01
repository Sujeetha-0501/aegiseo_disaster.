"""Unit tests for GeoJSON (RFC 7946) and formula-safe CSV exporters."""

import csv
import io
import json
import unittest

from app.exporter import records_to_csv_str, records_to_geojson_str, sanitize_csv_cell


class TestExporter(unittest.TestCase):
    """Verify valid GeoJSON geometry/properties and CSV formula injection protection."""

    def setUp(self) -> None:
        self.records = [
            {
                "id": "det-1",
                "cluster_id": "CL-A",
                "frame_index": 0,
                "timestamp": "2026-12-01T08:14:05Z",
                "object_class": "person",
                "label": "=CMD('calc')",
                "damage_state": "critical",
                "confidence": 0.94,
                "bbox": {"x": 100.0, "y": 200.0, "w": 30.0, "h": 50.0},
                "lat": 17.005123,
                "lon": 81.778456,
                "ground_elevation_m": 14.0,
                "slant_range_m": 142.5,
                "estimated_uncertainty_m": 2.4,
                "sensor_source": "UAV-EO",
            }
        ]

    def test_geojson_valid_feature_collection(self) -> None:
        raw = records_to_geojson_str(self.records, {"id": "godavari_flood", "title": "Test", "location": "AP"})
        parsed = json.loads(raw)
        self.assertEqual(parsed["type"], "FeatureCollection")
        self.assertEqual(len(parsed["features"]), 1)
        feat = parsed["features"][0]
        self.assertEqual(feat["geometry"]["type"], "Point")
        self.assertEqual(feat["geometry"]["coordinates"], [81.778456, 17.005123, 14.0])
        self.assertEqual(feat["properties"]["object_class"], "person")
        self.assertEqual(feat["properties"]["bbox_px"], [100.0, 200.0, 30.0, 50.0])

    def test_csv_neutralizes_formula_injection(self) -> None:
        self.assertEqual(sanitize_csv_cell("=1+1"), "'=1+1")
        self.assertEqual(sanitize_csv_cell("+SUM(A1)"), "'+SUM(A1)")
        self.assertEqual(sanitize_csv_cell("-2+3"), "'-2+3")
        self.assertEqual(sanitize_csv_cell("@cmd"), "'@cmd")

        csv_str = records_to_csv_str(self.records)
        rows = list(csv.DictReader(io.StringIO(csv_str)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "'=CMD('calc')")
        self.assertEqual(rows[0]["object_class"], "person")


if __name__ == "__main__":
    unittest.main()
