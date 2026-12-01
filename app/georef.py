"""Photogrammetric UAV georeferencing and positional error evaluation."""

from __future__ import annotations

import math
from typing import Any

from app.models import BoundingBox, CameraIntrinsics, UAVTelemetry, ValidationError

EARTH_RADIUS_M = 6_378_137.0
TARGET_MAX_MPE_M = 10.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in metres between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def enu_to_wgs84(
    origin_lat: float,
    origin_lon: float,
    east_m: float,
    north_m: float,
) -> tuple[float, float]:
    """Convert local East-North metres offset to WGS84 (lat, lon)."""
    lat_rad = math.radians(origin_lat)
    d_lat = north_m / EARTH_RADIUS_M
    d_lon = east_m / (EARTH_RADIUS_M * max(1e-6, math.cos(lat_rad)))
    return (
        origin_lat + math.degrees(d_lat),
        origin_lon + math.degrees(d_lon),
    )


def wgs84_to_enu(
    origin_lat: float,
    origin_lon: float,
    target_lat: float,
    target_lon: float,
) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) to local East-North metres relative to origin."""
    lat_rad = math.radians(origin_lat)
    north_m = math.radians(target_lat - origin_lat) * EARTH_RADIUS_M
    east_m = math.radians(target_lon - origin_lon) * EARTH_RADIUS_M * math.cos(lat_rad)
    return (east_m, north_m)


def _undistort_normalized(x_d: float, y_d: float, k1: float) -> tuple[float, float]:
    """Invert radial distortion x_d = x * (1 + k1 * r^2) via fixed-point iteration."""
    if abs(k1) < 1e-9:
        return (x_d, y_d)
    x, y = x_d, y_d
    for _ in range(6):
        r2 = x * x + y * y
        denom = 1.0 + k1 * r2
        if denom <= 0.1:
            break
        x = x_d / denom
        y = y_d / denom
    return (x, y)


def _camera_ray_to_enu(
    x_n: float,
    y_n: float,
    telemetry: UAVTelemetry,
) -> tuple[float, float, float]:
    """Rotate normalized camera ray (x_n, y_n, 1.0) into local ENU frame."""
    phi = math.radians(telemetry.roll_deg)
    theta = math.radians(telemetry.pitch_deg)
    psi = math.radians(telemetry.yaw_deg)

    # 1. Roll around camera optical axis (+Z_cam)
    x1 = x_n * math.cos(phi) - y_n * math.sin(phi)
    y1 = x_n * math.sin(phi) + y_n * math.cos(phi)
    z1 = 1.0

    # 2. Align unpitched camera (+Z->North, +X->East, +Y->Down) and pitch around East
    e0 = x1
    n0 = z1
    u0 = -y1

    e_p = e0
    n_p = n0 * math.cos(theta) - u0 * math.sin(theta)
    u_p = n0 * math.sin(theta) + u0 * math.cos(theta)

    # 3. Yaw clockwise from True North around Up axis
    e_enu = e_p * math.cos(psi) + n_p * math.sin(psi)
    n_enu = -e_p * math.sin(psi) + n_p * math.cos(psi)
    u_enu = u_p

    norm = math.sqrt(e_enu * e_enu + n_enu * n_enu + u_enu * u_enu)
    return (e_enu / norm, n_enu / norm, u_enu / norm)


def georeference_pixel(
    u_px: float,
    v_px: float,
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> dict[str, Any]:
    """Intersect camera ray from pixel (u_px, v_px) with ground plane."""
    agl_m = telemetry.altitude_m - telemetry.ground_elevation_m
    if agl_m <= 1.0:
        raise ValidationError("UAV altitude above ground must be > 1.0 m")

    fx_px = (intrinsics.focal_length_mm / intrinsics.sensor_width_mm) * intrinsics.image_width_px
    fy_px = (intrinsics.focal_length_mm / intrinsics.sensor_height_mm) * intrinsics.image_height_px

    x_d = (u_px - intrinsics.cx) / fx_px
    y_d = (v_px - intrinsics.cy) / fy_px
    x_n, y_n = _undistort_normalized(x_d, y_d, intrinsics.k1)

    e_dir, n_dir, u_dir = _camera_ray_to_enu(x_n, y_n, telemetry)
    if u_dir >= -0.05:
        raise ValidationError(
            "Camera ray points at or above horizon; cannot intersect ground plane reliably"
        )

    slant_range_m = agl_m / (-u_dir)
    east_m = e_dir * slant_range_m
    north_m = n_dir * slant_range_m
    lat, lon = enu_to_wgs84(telemetry.lat, telemetry.lon, east_m, north_m)

    # Theoretical 1-sigma positional uncertainty driven by GNSS HDOP + gimbal jitter + slant range
    incidence_factor = 1.0 / max(0.25, -u_dir)
    est_uncertainty_m = round(
        math.sqrt((1.4 * telemetry.gnss_hdop) ** 2 + (0.012 * slant_range_m * incidence_factor) ** 2),
        2,
    )

    return {
        "lat": round(lat, 7),
        "lon": round(lon, 7),
        "ground_elevation_m": round(telemetry.ground_elevation_m, 2),
        "east_offset_m": round(east_m, 2),
        "north_offset_m": round(north_m, 2),
        "slant_range_m": round(slant_range_m, 2),
        "estimated_uncertainty_m": est_uncertainty_m,
    }


def georeference_bbox(
    bbox: BoundingBox,
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    anchor: str = "bottom_center",
) -> dict[str, Any]:
    """Georeference a detection bounding box to ground coordinates."""
    u_px, v_px = bbox.ground_anchor(anchor=anchor)
    result = georeference_pixel(u_px, v_px, telemetry, intrinsics)
    result["anchor_px"] = [round(u_px, 2), round(v_px, 2)]
    return result


def project_world_to_pixel(
    target_lat: float,
    target_lon: float,
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float] | None:
    """Project WGS84 ground point back into UAV image pixel coordinates (u, v)."""
    east_m, north_m = wgs84_to_enu(telemetry.lat, telemetry.lon, target_lat, target_lon)
    up_m = -(telemetry.altitude_m - telemetry.ground_elevation_m)

    psi = math.radians(telemetry.yaw_deg)
    theta = math.radians(telemetry.pitch_deg)
    phi = math.radians(telemetry.roll_deg)

    # Undo yaw
    e_p = east_m * math.cos(psi) - north_m * math.sin(psi)
    n_p = east_m * math.sin(psi) + north_m * math.cos(psi)
    u_p = up_m

    # Undo pitch
    n0 = n_p * math.cos(theta) + u_p * math.sin(theta)
    u0 = -n_p * math.sin(theta) + u_p * math.cos(theta)
    e0 = e_p

    # Rolled camera coordinates
    x1, y1, z1 = e0, -u0, n0
    if z1 <= 0.1:
        return None

    # Undo roll
    x_c = x1 * math.cos(phi) + y1 * math.sin(phi)
    y_c = -x1 * math.sin(phi) + y1 * math.cos(phi)
    z_c = z1

    x_n = x_c / z_c
    y_n = y_c / z_c
    r2 = x_n * x_n + y_n * y_n
    factor = 1.0 + intrinsics.k1 * r2

    fx_px = (intrinsics.focal_length_mm / intrinsics.sensor_width_mm) * intrinsics.image_width_px
    fy_px = (intrinsics.focal_length_mm / intrinsics.sensor_height_mm) * intrinsics.image_height_px
    u = intrinsics.cx + fx_px * x_n * factor
    v = intrinsics.cy + fy_px * y_n * factor
    return (u, v)


def compute_ground_footprint(
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
) -> list[dict[str, float]]:
    """Compute the 4 ground corner coordinates of the UAV camera field of view."""
    corners = [
        (0.0, 0.0),
        (float(intrinsics.image_width_px), 0.0),
        (float(intrinsics.image_width_px), float(intrinsics.image_height_px)),
        (0.0, float(intrinsics.image_height_px)),
    ]
    polygon: list[dict[str, float]] = []
    for u_px, v_px in corners:
        try:
            geo = georeference_pixel(u_px, v_px, telemetry, intrinsics)
            polygon.append({"lat": geo["lat"], "lon": geo["lon"]})
        except ValidationError:
            # Clamp horizon-crossing corners gracefully
            geo = georeference_pixel(u_px, intrinsics.cy + 80.0, telemetry, intrinsics)
            polygon.append({"lat": geo["lat"], "lon": geo["lon"]})
    return polygon


def evaluate_georeferencing_accuracy(
    records: list[dict[str, Any]],
    target_mpe_m: float = TARGET_MAX_MPE_M,
) -> dict[str, Any]:
    """Evaluate Mean Positional Error (MPE), RMSE, P95, and max error against ground truth."""
    errors: list[float] = []
    per_object: list[dict[str, Any]] = []

    for rec in records:
        gt_lat = rec.get("gt_lat")
        gt_lon = rec.get("gt_lon")
        est_lat = rec.get("lat")
        est_lon = rec.get("lon")
        if gt_lat is None or gt_lon is None or est_lat is None or est_lon is None:
            continue
        err_m = haversine_distance_m(float(est_lat), float(est_lon), float(gt_lat), float(gt_lon))
        errors.append(err_m)
        per_object.append(
            {
                "id": rec.get("id", "unknown"),
                "object_class": rec.get("object_class", "unknown"),
                "error_m": round(err_m, 2),
                "within_target": err_m <= target_mpe_m,
            }
        )

    if not errors:
        return {
            "sample_count": 0,
            "mean_positional_error_m": 0.0,
            "rmse_m": 0.0,
            "p95_error_m": 0.0,
            "max_error_m": 0.0,
            "min_error_m": 0.0,
            "target_mpe_m": target_mpe_m,
            "meets_target": True,
            "per_object": [],
        }

    sorted_err = sorted(errors)
    n = len(errors)
    mpe = sum(errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)

    return {
        "sample_count": n,
        "mean_positional_error_m": round(mpe, 2),
        "rmse_m": round(rmse, 2),
        "p95_error_m": round(sorted_err[p95_idx], 2),
        "max_error_m": round(sorted_err[-1], 2),
        "min_error_m": round(sorted_err[0], 2),
        "target_mpe_m": target_mpe_m,
        "meets_target": mpe <= target_mpe_m,
        "per_object": per_object,
    }
