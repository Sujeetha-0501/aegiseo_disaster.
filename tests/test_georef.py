"""Unit tests for photogrammetric UAV georeferencing and MPE evaluation."""

import unittest

from app.agents import run_agentic_pipeline
from app.datasets import get_all_scenarios
from app.georef import (
    compute_ground_footprint,
    enu_to_wgs84,
    evaluate_georeferencing_accuracy,
    georeference_pixel,
    haversine_distance_m,
    project_world_to_pixel,
)
from app.models import CameraIntrinsics, UAVTelemetry, ValidationError


class TestGeoreferencing(unittest.TestCase):
    """Verify ray-ground intersection, inverse consistency, and <=10m MPE."""

    def setUp(self) -> None:
        self.intrinsics = CameraIntrinsics(
            focal_length_mm=24.0,
            sensor_width_mm=36.0,
            sensor_height_mm=24.0,
            image_width_px=1280,
            image_height_px=720,
            cx=640.0,
            cy=360.0,
            k1=-0.02,
        )

    def test_nadir_principal_point_hits_directly_below_uav(self) -> None:
        tel = UAVTelemetry(
            lat=17.005, lon=81.778, altitude_m=120.0, yaw_deg=0.0, pitch_deg=-90.0
        )
        res = georeference_pixel(640.0, 360.0, tel, self.intrinsics)
        err = haversine_distance_m(res["lat"], res["lon"], tel.lat, tel.lon)
        self.assertLess(err, 0.05)
        self.assertAlmostEqual(res["slant_range_m"], 120.0, places=1)

    def test_oblique_45_deg_east_offset_matches_altitude(self) -> None:
        tel = UAVTelemetry(
            lat=17.005, lon=81.778, altitude_m=100.0, yaw_deg=90.0, pitch_deg=-45.0
        )
        res = georeference_pixel(640.0, 360.0, tel, self.intrinsics)
        self.assertAlmostEqual(res["east_offset_m"], 100.0, delta=0.5)
        self.assertAlmostEqual(res["north_offset_m"], 0.0, delta=0.5)

    def test_forward_inverse_roundtrip_with_distortion_and_roll(self) -> None:
        tel = UAVTelemetry(
            lat=20.502,
            lon=86.418,
            altitude_m=140.0,
            ground_elevation_m=10.0,
            yaw_deg=37.0,
            pitch_deg=-55.0,
            roll_deg=3.5,
        )
        gt_lat, gt_lon = enu_to_wgs84(tel.lat, tel.lon, 48.0, 72.0)
        pixel = project_world_to_pixel(gt_lat, gt_lon, tel, self.intrinsics)
        self.assertIsNotNone(pixel)
        u, v = pixel  # type: ignore[misc]
        recovered = georeference_pixel(u, v, tel, self.intrinsics)
        err_m = haversine_distance_m(recovered["lat"], recovered["lon"], gt_lat, gt_lon)
        self.assertLess(err_m, 0.05)

    def test_horizon_pointing_ray_raises_validation_error(self) -> None:
        tel = UAVTelemetry(
            lat=17.0, lon=81.0, altitude_m=100.0, yaw_deg=0.0, pitch_deg=-5.0
        )
        with self.assertRaises(ValidationError):
            georeference_pixel(640.0, 10.0, tel, self.intrinsics)

    def test_ground_footprint_returns_four_corners(self) -> None:
        tel = UAVTelemetry(
            lat=17.005, lon=81.778, altitude_m=120.0, yaw_deg=15.0, pitch_deg=-60.0
        )
        fp = compute_ground_footprint(tel, self.intrinsics)
        self.assertEqual(len(fp), 4)
        for corner in fp:
            self.assertIn("lat", corner)
            self.assertIn("lon", corner)

    def test_all_scenarios_meet_10m_mean_positional_error_target(self) -> None:
        for sid, scenario in get_all_scenarios().items():
            res = run_agentic_pipeline(scenario)
            acc = res["accuracy"]
            self.assertGreater(acc["sample_count"], 0, msg=f"No samples in {sid}")
            self.assertTrue(
                acc["meets_target"],
                msg=f"{sid} MPE {acc['mean_positional_error_m']}m exceeded 10m",
            )
            self.assertLessEqual(acc["mean_positional_error_m"], 10.0)

    def test_accuracy_evaluator_handles_empty_records(self) -> None:
        res = evaluate_georeferencing_accuracy([])
        self.assertEqual(res["sample_count"], 0)
        self.assertEqual(res["mean_positional_error_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
