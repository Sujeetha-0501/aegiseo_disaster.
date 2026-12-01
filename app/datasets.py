"""Multi-modal, multi-temporal, ISRO-aligned disaster scenarios and road networks."""

from __future__ import annotations

import math
from typing import Any

from app.georef import enu_to_wgs84, project_world_to_pixel
from app.models import CameraIntrinsics, UAVTelemetry


def _build_frame_detections(
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    targets: list[dict[str, Any]],
    frame_index: int,
    timestamp_iso: str,
) -> dict[str, Any]:
    """Project ground targets into realistic UAV bounding boxes with bounded sensor noise."""
    detections: list[dict[str, Any]] = []
    # Deterministic small GNSS/IMU jitter per frame (realistic RTK/SBAS drone telemetry)
    gnss_east_err = 1.1 * math.sin(frame_index * 1.3 + 0.4)
    gnss_north_err = 1.2 * math.cos(frame_index * 0.9 + 0.2)
    reported_lat, reported_lon = enu_to_wgs84(
        telemetry.lat, telemetry.lon, gnss_east_err, gnss_north_err
    )
    reported_telemetry = UAVTelemetry(
        lat=round(reported_lat, 7),
        lon=round(reported_lon, 7),
        altitude_m=round(telemetry.altitude_m + 0.6 * math.sin(frame_index), 2),
        yaw_deg=round(telemetry.yaw_deg + 0.35 * math.cos(frame_index * 1.1), 2),
        pitch_deg=round(telemetry.pitch_deg + 0.25 * math.sin(frame_index * 0.7), 2),
        roll_deg=round(telemetry.roll_deg + 0.2 * math.sin(frame_index * 1.7), 2),
        ground_elevation_m=telemetry.ground_elevation_m,
        gnss_hdop=telemetry.gnss_hdop,
    )

    for idx, tgt in enumerate(targets):
        # Project using true UAV pose to simulate real optical capture of ground truth
        proj = project_world_to_pixel(tgt["gt_lat"], tgt["gt_lon"], telemetry, intrinsics)
        if proj is None:
            continue
        u_ground, v_ground = proj
        # Ensure target lies within visible sensor bounds
        if not (40.0 <= u_ground <= intrinsics.image_width_px - 40.0):
            continue
        if not (50.0 <= v_ground <= intrinsics.image_height_px - 20.0):
            continue

        # Size bbox appropriately by object class & altitude
        scale = 120.0 / max(40.0, telemetry.altitude_m)
        cls = tgt["object_class"]
        if cls == "person":
            bw, bh = 26.0 * scale, 44.0 * scale
        elif cls == "vehicle":
            bw, bh = 68.0 * scale, 42.0 * scale
        elif cls == "building":
            bw, bh = 132.0 * scale, 96.0 * scale
        else:  # affected_area
            bw, bh = 210.0 * scale, 130.0 * scale

        # Small realistic detector bbox quantization jitter (+-2.5 px)
        du = 2.2 * math.sin(idx * 2.1 + frame_index)
        dv = 2.0 * math.cos(idx * 1.7 + frame_index)
        bx = max(4.0, min(intrinsics.image_width_px - bw - 4.0, u_ground - bw / 2.0 + du))
        by = max(4.0, min(intrinsics.image_height_px - bh - 4.0, v_ground - bh + dv))

        detections.append(
            {
                "id": f"det-f{frame_index + 1}-{tgt['id']}",
                "target_ref": tgt["id"],
                "cluster_id": tgt["cluster_id"],
                "object_class": cls,
                "label": tgt["label"],
                "confidence": tgt["confidence"],
                "damage_state": tgt["damage_state"],
                "bbox": {
                    "x": round(bx, 1),
                    "y": round(by, 1),
                    "w": round(bw, 1),
                    "h": round(bh, 1),
                },
                "gt_lat": tgt["gt_lat"],
                "gt_lon": tgt["gt_lon"],
                "timestamp": timestamp_iso,
                "frame_index": frame_index,
                "trapped_count": tgt.get("trapped_count", 0),
                "sensor_source": tgt.get("sensor_source", "UAV-EO + SAR"),
            }
        )

    return {
        "frame_index": frame_index,
        "frame_id": f"UAV-F{frame_index + 1:03d}",
        "timestamp": timestamp_iso,
        "telemetry": reported_telemetry.to_dict(),
        "detections": detections,
    }


def _godavari_scenario() -> dict[str, Any]:
    """Scenario 1: Godavari River Basin Flash Flood (Rajahmundry Sector)."""
    origin_lat, origin_lon = 17.0050, 81.7780
    intrinsics = CameraIntrinsics(
        focal_length_mm=24.0,
        sensor_width_mm=36.0,
        sensor_height_mm=24.0,
        image_width_px=1280,
        image_height_px=720,
        cx=640.0,
        cy=360.0,
        k1=-0.018,
    )

    def pt(e_m: float, n_m: float) -> tuple[float, float]:
        lat, lon = enu_to_wgs84(origin_lat, origin_lon, e_m, n_m)
        return (round(lat, 7), round(lon, 7))

    # Ground truth targets across 3 disaster clusters
    targets = [
        # Cluster A: Riverbank Hamlet (Cut off by inundated approach bridge)
        {"id": "p1", "cluster_id": "CL-A", "object_class": "person", "label": "Stranded civilians on roof", "confidence": 0.94, "damage_state": "critical", "trapped_count": 7, "gt_lat": pt(-210, 145)[0], "gt_lon": pt(-210, 145)[1]},
        {"id": "p2", "cluster_id": "CL-A", "object_class": "person", "label": "Elderly person waving", "confidence": 0.91, "damage_state": "critical", "trapped_count": 3, "gt_lat": pt(-192, 132)[0], "gt_lon": pt(-192, 132)[1]},
        {"id": "b1", "cluster_id": "CL-A", "object_class": "building", "label": "Submerged Anganwadi Center", "confidence": 0.96, "damage_state": "major", "trapped_count": 0, "gt_lat": pt(-205, 140)[0], "gt_lon": pt(-205, 140)[1]},
        {"id": "a1", "cluster_id": "CL-A", "object_class": "affected_area", "label": "Deep floodwater pocket (2.1m)", "confidence": 0.93, "damage_state": "submerged", "trapped_count": 0, "gt_lat": pt(-185, 125)[0], "gt_lon": pt(-185, 125)[1], "sensor_source": "EOS-04 SAR + UAV"},
        # Cluster B: NH-16 Lowland Market (Restricted 4x4 access)
        {"id": "v1", "cluster_id": "CL-B", "object_class": "vehicle", "label": "Stalled relief truck", "confidence": 0.92, "damage_state": "minor", "trapped_count": 2, "gt_lat": pt(65, -20)[0], "gt_lon": pt(65, -20)[1]},
        {"id": "p3", "cluster_id": "CL-B", "object_class": "person", "label": "Driver & passengers stranded", "confidence": 0.89, "damage_state": "moderate", "trapped_count": 4, "gt_lat": pt(74, -14)[0], "gt_lon": pt(74, -14)[1]},
        {"id": "b2", "cluster_id": "CL-B", "object_class": "building", "label": "Market warehouse roof damage", "confidence": 0.95, "damage_state": "major", "trapped_count": 0, "gt_lat": pt(90, -35)[0], "gt_lon": pt(90, -35)[1]},
        {"id": "a2", "cluster_id": "CL-B", "object_class": "affected_area", "label": "Waterlogged market plaza (0.9m)", "confidence": 0.90, "damage_state": "flooded", "trapped_count": 0, "gt_lat": pt(80, -25)[0], "gt_lon": pt(80, -25)[1]},
        # Cluster C: Eastward Clinic & Culvert (Passable road corridor)
        {"id": "b3", "cluster_id": "CL-C", "object_class": "building", "label": "Primary Health Annex", "confidence": 0.97, "damage_state": "minor", "trapped_count": 0, "gt_lat": pt(275, 95)[0], "gt_lon": pt(275, 95)[1]},
        {"id": "v2", "cluster_id": "CL-C", "object_class": "vehicle", "label": "Flooded ambulance van", "confidence": 0.88, "damage_state": "major", "trapped_count": 1, "gt_lat": pt(255, 82)[0], "gt_lon": pt(255, 82)[1]},
        {"id": "p4", "cluster_id": "CL-C", "object_class": "person", "label": "Paramedics requesting evac", "confidence": 0.90, "damage_state": "moderate", "trapped_count": 3, "gt_lat": pt(264, 88)[0], "gt_lon": pt(264, 88)[1]},
    ]

    # 5 UAV Mission Frames flying West -> East with oblique & nadir sweeps
    poses = [
        (-230, 75, 130.0, 15.0, -58.0, 0.5, "2026-12-01T08:14:05Z"),
        (-150, 55, 135.0, 35.0, -55.0, -0.4, "2026-12-01T08:14:15Z"),
        (35, -85, 125.0, 22.0, -54.0, 0.3, "2026-12-01T08:14:28Z"),
        (145, -60, 130.0, 48.0, -56.0, -0.3, "2026-12-01T08:14:40Z"),
        (250, 25, 120.0, 18.0, -60.0, 0.2, "2026-12-01T08:14:52Z"),
    ]
    frames = []
    for i, (e, n, alt, yaw, pitch, roll, ts) in enumerate(poses):
        dlat, dlon = pt(e, n)
        tel = UAVTelemetry(
            lat=dlat,
            lon=dlon,
            altitude_m=alt,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            ground_elevation_m=14.0,
            gnss_hdop=1.1,
        )
        frames.append(_build_frame_detections(tel, intrinsics, targets, i, ts))

    # Road network nodes & edges
    nodes = [
        {"id": "N-DEPOT", "name": "NDRF & Civil Supply Base", "lat": pt(390, -240)[0], "lon": pt(390, -240)[1]},
        {"id": "N-HOSP", "name": "District Hospital Junction", "lat": pt(330, -80)[0], "lon": pt(330, -80)[1]},
        {"id": "N-CL-C", "name": "East Clinic Gate", "lat": pt(268, 86)[0], "lon": pt(268, 86)[1]},
        {"id": "N-MID", "name": "Bypass Flyover", "lat": pt(130, -140)[0], "lon": pt(130, -140)[1]},
        {"id": "N-CL-B", "name": "Lowland Market Square", "lat": pt(72, -22)[0], "lon": pt(72, -22)[1]},
        {"id": "N-BRIDGE", "name": "Godavari Culvert Bridge", "lat": pt(-85, 55)[0], "lon": pt(-85, 55)[1]},
        {"id": "N-CL-A", "name": "Riverbank Hamlet", "lat": pt(-202, 138)[0], "lon": pt(-202, 138)[1]},
        {"id": "N-NORTH", "name": "Upland High School Shelter", "lat": pt(-45, 255)[0], "lon": pt(-45, 255)[1]},
    ]
    edges = [
        {"id": "E1", "name": "NH-16 Elevated Link", "from_node": "N-DEPOT", "to_node": "N-HOSP", "status": "passable", "speed_kmh": 48},
        {"id": "E2", "name": "Hospital Ridge Road", "from_node": "N-HOSP", "to_node": "N-CL-C", "status": "passable", "speed_kmh": 40},
        {"id": "E3", "name": "South Ring Bypass", "from_node": "N-DEPOT", "to_node": "N-MID", "status": "passable", "speed_kmh": 45},
        {"id": "E4", "name": "Market Feeder Causeway", "from_node": "N-MID", "to_node": "N-CL-B", "status": "restricted", "speed_kmh": 14, "hazard": "0.6m standing water"},
        {"id": "E5", "name": "East-Market Connector", "from_node": "N-CL-C", "to_node": "N-CL-B", "status": "blocked", "speed_kmh": 0, "hazard": "Washed-out culvert"},
        {"id": "E6", "name": "Godavari Culvert Bridge", "from_node": "N-CL-B", "to_node": "N-BRIDGE", "status": "blocked", "speed_kmh": 0, "hazard": "Bridge submerged 2.3m"},
        {"id": "E7", "name": "Hamlet Embankment Trail", "from_node": "N-BRIDGE", "to_node": "N-CL-A", "status": "blocked", "speed_kmh": 0, "hazard": "Embankment breached"},
        {"id": "E8", "name": "North Upland Diversion", "from_node": "N-CL-C", "to_node": "N-NORTH", "status": "passable", "speed_kmh": 36},
        {"id": "E9", "name": "North-Hamlet Ferry Road", "from_node": "N-NORTH", "to_node": "N-CL-A", "status": "blocked", "speed_kmh": 0, "hazard": "Overflow channel 1.9m"},
    ]

    facilities = [
        {"id": "FAC-H1", "name": "Rajahmundry District Hospital", "type": "hospital", "status": "operational", "capacity": 180, "lat": pt(335, -75)[0], "lon": pt(335, -75)[1]},
        {"id": "FAC-S1", "name": "Upland Govt School Shelter", "type": "shelter", "status": "operational", "capacity": 420, "lat": pt(-45, 255)[0], "lon": pt(-45, 255)[1]},
        {"id": "FAC-P1", "name": "Riverbank 33kV Substation", "type": "power", "status": "offline", "capacity": 0, "lat": pt(-130, 175)[0], "lon": pt(-130, 175)[1]},
    ]
    depots = [
        {"id": "DEP-1", "name": "NDRF 10th Bn Forward Base", "lat": pt(390, -240)[0], "lon": pt(390, -240)[1]},
        {"id": "DEP-2", "name": "District Hospital Staging", "lat": pt(330, -80)[0], "lon": pt(330, -80)[1]},
    ]

    clusters = {
        "CL-A": {"name": "Sector Alpha — Riverbank Hamlet", "population_exposed": 340, "critical_facility_nearby": "33kV Substation (Offline)", "flood_depth_m": 2.1, "sar_backscatter_db": -19.4, "hyperspectral_index": "High Turbidity Silt-Water"},
        "CL-B": {"name": "Sector Bravo — Lowland Market", "population_exposed": 210, "critical_facility_nearby": "Grain Storage Hub", "flood_depth_m": 0.9, "sar_backscatter_db": -14.8, "hyperspectral_index": "Mixed Urban Runoff"},
        "CL-C": {"name": "Sector Charlie — East Health Annex", "population_exposed": 115, "critical_facility_nearby": "Primary Health Annex", "flood_depth_m": 0.3, "sar_backscatter_db": -9.2, "hyperspectral_index": "Shallow Surface Pooling"},
    }

    satellite = {
        "isro_mission": "ISRO DMSP — Resourcesat-2A + EOS-04 (RISAT-1A) SAR + HySIS",
        "acquisition_pre": "2026-11-24T05:10:00Z (Pre-Flood Baseline)",
        "acquisition_post": "2026-12-01T06:45:00Z (Cloud-Penetrating SAR + UAV)",
        "cloud_cover_pct": 78,
        "sar_flood_area_sqkm": 14.6,
        "temporal_change_pct": 42.3,
        "flood_polygons": [
            [pt(-270, 210), pt(-70, 210), pt(-55, 25), pt(-275, 55)],
            [pt(25, 20), pt(145, 20), pt(145, -75), pt(25, -75)],
        ],
        "change_hotspots": [
            {"label": "SAR Water Expansion +310%", "lat": pt(-195, 135)[0], "lon": pt(-195, 135)[1], "intensity": 0.95},
            {"label": "Culvert Scour Change", "lat": pt(-85, 55)[0], "lon": pt(-85, 55)[1], "intensity": 0.88},
            {"label": "Market Roof/Water Delta", "lat": pt(75, -25)[0], "lon": pt(75, -25)[1], "intensity": 0.68},
        ],
    }

    return {
        "id": "godavari_flood",
        "title": "Godavari Basin Flash Flood",
        "disaster_type": "Flood",
        "location": "Rajahmundry Sector, Andhra Pradesh",
        "origin": {"lat": origin_lat, "lon": origin_lon},
        "intrinsics": intrinsics.to_dict(),
        "frames": frames,
        "road_network": {"nodes": nodes, "edges": edges},
        "facilities": facilities,
        "depots": depots,
        "clusters": clusters,
        "satellite": satellite,
        "default_resources": {"rescue_teams": 5, "boats": 3, "ambulances": 4, "helicopters": 1, "medical_kits": 10},
    }


def _odisha_cyclone_scenario() -> dict[str, Any]:
    """Scenario 2: Bay of Bengal Coastal Cyclone Surge (Kendrapara Sector)."""
    origin_lat, origin_lon = 20.5020, 86.4180
    intrinsics = CameraIntrinsics(
        focal_length_mm=24.0,
        sensor_width_mm=36.0,
        sensor_height_mm=24.0,
        image_width_px=1280,
        image_height_px=720,
        cx=640.0,
        cy=360.0,
        k1=-0.015,
    )

    def pt(e_m: float, n_m: float) -> tuple[float, float]:
        lat, lon = enu_to_wgs84(origin_lat, origin_lon, e_m, n_m)
        return (round(lat, 7), round(lon, 7))

    targets = [
        {"id": "c-p1", "cluster_id": "CL-A", "object_class": "person", "label": "Fishermen stranded near jetty", "confidence": 0.93, "damage_state": "critical", "trapped_count": 9, "gt_lat": pt(-190, 120)[0], "gt_lon": pt(-190, 120)[1]},
        {"id": "c-b1", "cluster_id": "CL-A", "object_class": "building", "label": "Cyclone shelter annex roof torn", "confidence": 0.95, "damage_state": "destroyed", "trapped_count": 0, "gt_lat": pt(-175, 110)[0], "gt_lon": pt(-175, 110)[1]},
        {"id": "c-a1", "cluster_id": "CL-A", "object_class": "affected_area", "label": "Saline storm surge zone (1.8m)", "confidence": 0.94, "damage_state": "submerged", "trapped_count": 0, "gt_lat": pt(-180, 100)[0], "gt_lon": pt(-180, 100)[1]},
        {"id": "c-v1", "cluster_id": "CL-B", "object_class": "vehicle", "label": "Overturned utility van", "confidence": 0.91, "damage_state": "major", "trapped_count": 2, "gt_lat": pt(50, -10)[0], "gt_lon": pt(50, -10)[1]},
        {"id": "c-b2", "cluster_id": "CL-B", "object_class": "building", "label": "Coastal school wall breach", "confidence": 0.92, "damage_state": "major", "trapped_count": 0, "gt_lat": pt(70, -25)[0], "gt_lon": pt(70, -25)[1]},
        {"id": "c-p2", "cluster_id": "CL-B", "object_class": "person", "label": "Family awaiting evacuation", "confidence": 0.90, "damage_state": "critical", "trapped_count": 5, "gt_lat": pt(62, -18)[0], "gt_lon": pt(62, -18)[1]},
        {"id": "c-b3", "cluster_id": "CL-C", "object_class": "building", "label": "Telecom relay & clinic", "confidence": 0.96, "damage_state": "minor", "trapped_count": 0, "gt_lat": pt(245, 75)[0], "gt_lon": pt(245, 75)[1]},
    ]

    poses = [
        (-215, 50, 130.0, 20.0, -58.0, 0.4, "2026-12-01T07:30:10Z"),
        (-130, 35, 130.0, 35.0, -56.0, -0.3, "2026-12-01T07:30:22Z"),
        (35, -75, 125.0, 20.0, -55.0, 0.3, "2026-12-01T07:30:35Z"),
        (215, 10, 125.0, 25.0, -58.0, -0.2, "2026-12-01T07:30:48Z"),
    ]
    frames = []
    for i, (e, n, alt, yaw, pitch, roll, ts) in enumerate(poses):
        dlat, dlon = pt(e, n)
        tel = UAVTelemetry(dlat, dlon, alt, yaw, pitch, roll, ground_elevation_m=4.0, gnss_hdop=1.2)
        frames.append(_build_frame_detections(tel, intrinsics, targets, i, ts))

    nodes = [
        {"id": "N-DEPOT", "name": "ODRAF Coastal Base", "lat": pt(360, -200)[0], "lon": pt(360, -200)[1]},
        {"id": "N-CL-C", "name": "Inland Clinic Junction", "lat": pt(245, 75)[0], "lon": pt(245, 75)[1]},
        {"id": "N-MID", "name": "Treefall Clearing Point", "lat": pt(135, -90)[0], "lon": pt(135, -90)[1]},
        {"id": "N-CL-B", "name": "Coastal School Hub", "lat": pt(60, -15)[0], "lon": pt(60, -15)[1]},
        {"id": "N-CL-A", "name": "Jetty Hamlet", "lat": pt(-180, 110)[0], "lon": pt(-180, 110)[1]},
    ]
    edges = [
        {"id": "E1", "name": "Inland Cyclone Highway", "from_node": "N-DEPOT", "to_node": "N-CL-C", "status": "passable", "speed_kmh": 45},
        {"id": "E2", "name": "Panchayat Link Road", "from_node": "N-DEPOT", "to_node": "N-MID", "status": "passable", "speed_kmh": 38},
        {"id": "E3", "name": "Downed-Pole Avenue", "from_node": "N-MID", "to_node": "N-CL-B", "status": "restricted", "speed_kmh": 12, "hazard": "Fallen trees & power lines"},
        {"id": "E4", "name": "Jetty Causeway", "from_node": "N-CL-B", "to_node": "N-CL-A", "status": "blocked", "speed_kmh": 0, "hazard": "Storm surge breach"},
    ]
    facilities = [
        {"id": "FAC-H1", "name": "Kendrapara Sub-Divisional Hospital", "type": "hospital", "status": "operational", "capacity": 140, "lat": pt(260, 80)[0], "lon": pt(260, 80)[1]},
        {"id": "FAC-S1", "name": "Inland Cyclone Shelter #4", "type": "shelter", "status": "operational", "capacity": 600, "lat": pt(210, -150)[0], "lon": pt(210, -150)[1]},
    ]
    depots = [{"id": "DEP-1", "name": "ODRAF Coastal Base", "lat": pt(360, -200)[0], "lon": pt(360, -200)[1]}]
    clusters = {
        "CL-A": {"name": "Sector Alpha — Tidal Jetty Hamlet", "population_exposed": 290, "critical_facility_nearby": "Fisheries Jetty", "flood_depth_m": 1.8, "sar_backscatter_db": -18.6, "hyperspectral_index": "Saline Surge + Debris"},
        "CL-B": {"name": "Sector Bravo — Coastal School Ward", "population_exposed": 185, "critical_facility_nearby": "Coastal School", "flood_depth_m": 0.7, "sar_backscatter_db": -13.1, "hyperspectral_index": "Roof Metal / Wet Vegetation"},
        "CL-C": {"name": "Sector Charlie — Inland Relay Clinic", "population_exposed": 95, "critical_facility_nearby": "Sub-Divisional Hospital", "flood_depth_m": 0.1, "sar_backscatter_db": -7.5, "hyperspectral_index": "Intact Concrete"},
    }
    satellite = {
        "isro_mission": "ISRO DMSP — Oceansat-3 + EOS-04 SAR + Cartosat-3",
        "acquisition_pre": "2026-11-27T04:50:00Z (Pre-Landfall)",
        "acquisition_post": "2026-12-01T05:30:00Z (Post-Landfall SAR)",
        "cloud_cover_pct": 92,
        "sar_flood_area_sqkm": 22.1,
        "temporal_change_pct": 51.8,
        "flood_polygons": [[pt(-250, 175), pt(-85, 175), pt(-90, 20), pt(-255, 30)]],
        "change_hotspots": [
            {"label": "Surge Inundation +280%", "lat": pt(-180, 110)[0], "lon": pt(-180, 110)[1], "intensity": 0.94},
            {"label": "Canopy & Roof Loss", "lat": pt(60, -15)[0], "lon": pt(60, -15)[1], "intensity": 0.77},
        ],
    }

    return {
        "id": "odisha_cyclone",
        "title": "Odisha Coastal Cyclone Surge",
        "disaster_type": "Cyclone",
        "location": "Kendrapara Sector, Odisha",
        "origin": {"lat": origin_lat, "lon": origin_lon},
        "intrinsics": intrinsics.to_dict(),
        "frames": frames,
        "road_network": {"nodes": nodes, "edges": edges},
        "facilities": facilities,
        "depots": depots,
        "clusters": clusters,
        "satellite": satellite,
        "default_resources": {"rescue_teams": 4, "boats": 3, "ambulances": 3, "helicopters": 1, "medical_kits": 9},
    }


def _himalayan_quake_scenario() -> dict[str, Any]:
    """Scenario 3: Himalayan Foothill Earthquake & Landslide (Uttarakhand)."""
    origin_lat, origin_lon = 30.1420, 78.7740
    intrinsics = CameraIntrinsics(
        focal_length_mm=24.0,
        sensor_width_mm=36.0,
        sensor_height_mm=24.0,
        image_width_px=1280,
        image_height_px=720,
        cx=640.0,
        cy=360.0,
        k1=-0.016,
    )

    def pt(e_m: float, n_m: float) -> tuple[float, float]:
        lat, lon = enu_to_wgs84(origin_lat, origin_lon, e_m, n_m)
        return (round(lat, 7), round(lon, 7))

    targets = [
        {"id": "q-b1", "cluster_id": "CL-A", "object_class": "building", "label": "Collapsed 3-story guesthouse", "confidence": 0.96, "damage_state": "destroyed", "trapped_count": 0, "gt_lat": pt(-185, 130)[0], "gt_lon": pt(-185, 130)[1]},
        {"id": "q-p1", "cluster_id": "CL-A", "object_class": "person", "label": "Survivors at rubble edge", "confidence": 0.92, "damage_state": "critical", "trapped_count": 8, "gt_lat": pt(-172, 122)[0], "gt_lon": pt(-172, 122)[1]},
        {"id": "q-a1", "cluster_id": "CL-A", "object_class": "affected_area", "label": "Landslide scarp blocking valley", "confidence": 0.95, "damage_state": "blocked", "trapped_count": 0, "gt_lat": pt(-145, 95)[0], "gt_lon": pt(-145, 95)[1]},
        {"id": "q-v1", "cluster_id": "CL-B", "object_class": "vehicle", "label": "Bus pinned by rockfall", "confidence": 0.91, "damage_state": "major", "trapped_count": 6, "gt_lat": pt(55, -15)[0], "gt_lon": pt(55, -15)[1]},
        {"id": "q-b2", "cluster_id": "CL-B", "object_class": "building", "label": "Cracked Panchayat hall", "confidence": 0.93, "damage_state": "major", "trapped_count": 0, "gt_lat": pt(78, -30)[0], "gt_lon": pt(78, -30)[1]},
        {"id": "q-b3", "cluster_id": "CL-C", "object_class": "building", "label": "Helipad staging depot", "confidence": 0.97, "damage_state": "intact", "trapped_count": 0, "gt_lat": pt(255, 80)[0], "gt_lon": pt(255, 80)[1]},
    ]

    poses = [
        (-210, 60, 140.0, 22.0, -58.0, 0.3, "2026-12-01T09:05:10Z"),
        (30, -80, 135.0, 20.0, -56.0, -0.2, "2026-12-01T09:05:26Z"),
        (220, 15, 130.0, 25.0, -58.0, 0.2, "2026-12-01T09:05:42Z"),
    ]
    frames = []
    for i, (e, n, alt, yaw, pitch, roll, ts) in enumerate(poses):
        dlat, dlon = pt(e, n)
        tel = UAVTelemetry(dlat, dlon, alt, yaw, pitch, roll, ground_elevation_m=1420.0, gnss_hdop=1.3)
        # Note altitude_m above ground = 140 -> total AMSL = 1420 + 140
        tel = UAVTelemetry(dlat, dlon, 1420.0 + alt, yaw, pitch, roll, ground_elevation_m=1420.0, gnss_hdop=1.3)
        frames.append(_build_frame_detections(tel, intrinsics, targets, i, ts))

    nodes = [
        {"id": "N-DEPOT", "name": "SDRF Valley Command", "lat": pt(350, -190)[0], "lon": pt(350, -190)[1]},
        {"id": "N-CL-C", "name": "Helipad & Trauma Staging", "lat": pt(255, 80)[0], "lon": pt(255, 80)[1]},
        {"id": "N-CL-B", "name": "NH-58 Rockfall Bend", "lat": pt(55, -15)[0], "lon": pt(55, -15)[1]},
        {"id": "N-CL-A", "name": "Ridge Guesthouse Sector", "lat": pt(-180, 125)[0], "lon": pt(-180, 125)[1]},
    ]
    edges = [
        {"id": "E1", "name": "Valley Approach Road", "from_node": "N-DEPOT", "to_node": "N-CL-C", "status": "passable", "speed_kmh": 40},
        {"id": "E2", "name": "NH-58 Mountain Spur", "from_node": "N-DEPOT", "to_node": "N-CL-B", "status": "restricted", "speed_kmh": 15, "hazard": "Single-lane boulder debris"},
        {"id": "E3", "name": "Upper Ridge Switchback", "from_node": "N-CL-B", "to_node": "N-CL-A", "status": "blocked", "speed_kmh": 0, "hazard": "Complete landslide burial"},
    ]
    facilities = [
        {"id": "FAC-H1", "name": "Base Trauma Clinic", "type": "hospital", "status": "operational", "capacity": 90, "lat": pt(265, 85)[0], "lon": pt(265, 85)[1]},
        {"id": "FAC-S1", "name": "Helipad Relief Camp", "type": "shelter", "status": "operational", "capacity": 300, "lat": pt(245, 70)[0], "lon": pt(245, 70)[1]},
    ]
    depots = [{"id": "DEP-1", "name": "SDRF Valley Command", "lat": pt(350, -190)[0], "lon": pt(350, -190)[1]}]
    clusters = {
        "CL-A": {"name": "Sector Alpha — Upper Ridge Collapse", "population_exposed": 160, "critical_facility_nearby": "Ridge Guesthouse", "flood_depth_m": 0.0, "sar_backscatter_db": -6.2, "hyperspectral_index": "Fresh Exposed Clay/Concrete Dust"},
        "CL-B": {"name": "Sector Bravo — NH-58 Rockfall Bend", "population_exposed": 110, "critical_facility_nearby": "Panchayat Hall", "flood_depth_m": 0.0, "sar_backscatter_db": -7.8, "hyperspectral_index": "Crushed Granite Debris"},
        "CL-C": {"name": "Sector Charlie — Valley Helipad", "population_exposed": 45, "critical_facility_nearby": "Base Trauma Clinic", "flood_depth_m": 0.0, "sar_backscatter_db": -9.1, "hyperspectral_index": "Cleared Asphalt"},
    }
    satellite = {
        "isro_mission": "ISRO DMSP — Cartosat-3 (0.28m) + NISAR/EOS-04 InSAR Coherence",
        "acquisition_pre": "2026-11-15T06:15:00Z (Pre-Quake Stereo)",
        "acquisition_post": "2026-12-01T08:40:00Z (Post-Quake Coherence Loss)",
        "cloud_cover_pct": 24,
        "sar_flood_area_sqkm": 0.0,
        "temporal_change_pct": 37.9,
        "flood_polygons": [[pt(-230, 165), pt(-95, 165), pt(-100, 65), pt(-235, 75)]],
        "change_hotspots": [
            {"label": "InSAR Coherence Drop 0.79", "lat": pt(-180, 125)[0], "lon": pt(-180, 125)[1], "intensity": 0.96},
            {"label": "Slope Failure Scarp", "lat": pt(55, -15)[0], "lon": pt(55, -15)[1], "intensity": 0.74},
        ],
    }

    return {
        "id": "himalayan_quake",
        "title": "Himalayan Quake & Landslide",
        "disaster_type": "Earthquake",
        "location": "Pauri-Devprayag Ridge, Uttarakhand",
        "origin": {"lat": origin_lat, "lon": origin_lon},
        "intrinsics": intrinsics.to_dict(),
        "frames": frames,
        "road_network": {"nodes": nodes, "edges": edges},
        "facilities": facilities,
        "depots": depots,
        "clusters": clusters,
        "satellite": satellite,
        "default_resources": {"rescue_teams": 4, "boats": 0, "ambulances": 3, "helicopters": 2, "medical_kits": 10},
    }


def get_all_scenarios() -> dict[str, dict[str, Any]]:
    """Return dictionary of all available disaster scenarios keyed by id."""
    scenarios = [
        _godavari_scenario(),
        _odisha_cyclone_scenario(),
        _himalayan_quake_scenario(),
    ]
    return {s["id"]: s for s in scenarios}


def get_scenario(scenario_id: str) -> dict[str, Any] | None:
    """Return a single scenario by id, or None if not found."""
    return get_all_scenarios().get(scenario_id)
