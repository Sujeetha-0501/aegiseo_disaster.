"""Five-agent collaborative AI pipeline for disaster assessment and response."""

from __future__ import annotations

import time
from typing import Any

from app.georef import (
    compute_ground_footprint,
    evaluate_georeferencing_accuracy,
    georeference_bbox,
)
from app.models import BoundingBox, CameraIntrinsics, ResourcePool, UAVTelemetry
from app.routing import evaluate_accessibility

SEVERITY_WEIGHTS: dict[str, float] = {
    "intact": 0.05,
    "minor": 0.28,
    "moderate": 0.50,
    "flooded": 0.65,
    "major": 0.78,
    "blocked": 0.85,
    "submerged": 0.90,
    "destroyed": 0.95,
    "critical": 1.00,
}

EDGE_PROFILES: dict[str, dict[str, Any]] = {
    "edge_jetson_int8": {
        "name": "YOLOv8n-INT8 (Jetson Orin Nano 8GB)",
        "precision": "INT8 TensorRT",
        "fps": 42.5,
        "latency_ms": 23.5,
        "power_w": 12.0,
        "vram_mb": 640,
        "conf_calibration": 0.0,
    },
    "edge_fp16": {
        "name": "RT-DETR-FP16 (Jetson AGX Orin)",
        "precision": "FP16 TensorRT",
        "fps": 28.0,
        "latency_ms": 35.7,
        "power_w": 28.0,
        "vram_mb": 1480,
        "conf_calibration": 0.02,
    },
    "cloud_fp32": {
        "name": "Multimodal Swin-EO + SAR Fusion (Ground Station)",
        "precision": "FP32",
        "fps": 9.5,
        "latency_ms": 105.2,
        "power_w": 185.0,
        "vram_mb": 4820,
        "conf_calibration": 0.04,
    },
}


class ImageInterpretationAgent:
    """Agent 1: Fuses UAV optical detections with ISRO satellite multimodal layers."""

    name = "Image Interpretation Agent"

    def run(
        self,
        scenario: dict[str, Any],
        conf_threshold: float,
        edge_profile_id: str,
    ) -> dict[str, Any]:
        profile = EDGE_PROFILES.get(edge_profile_id, EDGE_PROFILES["edge_jetson_int8"])
        frames = scenario["frames"]
        filtered_frames: list[dict[str, Any]] = []
        unique_targets: dict[str, dict[str, Any]] = {}
        class_counts: dict[str, int] = {"person": 0, "vehicle": 0, "building": 0, "affected_area": 0}
        raw_total = 0

        for frame in frames:
            kept: list[dict[str, Any]] = []
            for det in frame["detections"]:
                raw_total += 1
                adj_conf = min(0.99, round(det["confidence"] + profile["conf_calibration"], 2))
                if adj_conf < conf_threshold:
                    continue
                enriched = {**det, "confidence": adj_conf}
                kept.append(enriched)
                ref = det["target_ref"]
                if ref not in unique_targets or adj_conf > unique_targets[ref]["confidence"]:
                    unique_targets[ref] = enriched
            filtered_frames.append({**frame, "detections": kept})

        for obj in unique_targets.values():
            cls = obj["object_class"]
            class_counts[cls] = class_counts.get(cls, 0) + 1

        sat = scenario["satellite"]
        summary = (
            f"Processed {len(frames)} UAV frames via {profile['name']} ({profile['fps']} FPS, "
            f"{profile['latency_ms']} ms/frame). Retained {len(unique_targets)} unique physical entities "
            f"across {sum(len(f['detections']) for f in filtered_frames)} frame observations "
            f"(conf >= {conf_threshold:.2f}), fused with {sat['isro_mission']}."
        )
        return {
            "frames": filtered_frames,
            "unique_targets": unique_targets,
            "class_counts": class_counts,
            "edge_telemetry": profile,
            "raw_observations": raw_total,
            "summary": summary,
        }


class DamageAnalysisAgent:
    """Agent 2: Evaluates infrastructure damage, flood/landslide extent, and road impact."""

    name = "Damage Analysis Agent"

    def run(
        self,
        scenario: dict[str, Any],
        unique_targets: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        cluster_meta = scenario["clusters"]
        cluster_findings: dict[str, dict[str, Any]] = {}

        for cid, meta in cluster_meta.items():
            cluster_findings[cid] = {
                "cluster_id": cid,
                "name": meta["name"],
                "population_exposed": meta["population_exposed"],
                "flood_depth_m": meta["flood_depth_m"],
                "sar_backscatter_db": meta["sar_backscatter_db"],
                "hyperspectral_index": meta["hyperspectral_index"],
                "critical_facility_nearby": meta["critical_facility_nearby"],
                "objects": [],
                "trapped_people": 0,
                "damaged_buildings": 0,
                "affected_vehicles": 0,
                "max_severity": 0.0,
                "avg_severity": 0.0,
            }

        for obj in unique_targets.values():
            cid = obj["cluster_id"]
            bucket = cluster_findings.get(cid)
            if not bucket:
                continue
            sev = SEVERITY_WEIGHTS.get(obj["damage_state"], 0.4)
            bucket["objects"].append(obj)
            bucket["max_severity"] = max(bucket["max_severity"], sev)
            if obj["object_class"] == "person":
                bucket["trapped_people"] += max(1, int(obj.get("trapped_count", 1)))
            elif obj["object_class"] == "building" and obj["damage_state"] in {
                "minor",
                "major",
                "destroyed",
            }:
                bucket["damaged_buildings"] += 1
            elif obj["object_class"] == "vehicle":
                bucket["affected_vehicles"] += 1
                bucket["trapped_people"] += int(obj.get("trapped_count", 0))

        for bucket in cluster_findings.values():
            objs = bucket["objects"]
            if objs:
                avg_s = sum(SEVERITY_WEIGHTS.get(o["damage_state"], 0.4) for o in objs) / len(objs)
                bucket["avg_severity"] = round(avg_s, 3)

        edges = scenario["road_network"]["edges"]
        blocked_count = sum(1 for e in edges if e["status"] == "blocked")
        restricted_count = sum(1 for e in edges if e["status"] == "restricted")

        summary = (
            f"Assessed {len(cluster_findings)} disaster sectors using multi-temporal change "
            f"(+{scenario['satellite']['temporal_change_pct']}% delta). Detected "
            f"{sum(b['trapped_people'] for b in cluster_findings.values())} stranded individuals, "
            f"{sum(b['damaged_buildings'] for b in cluster_findings.values())} damaged structures, "
            f"and {blocked_count} blocked / {restricted_count} restricted road corridors."
        )
        return {
            "clusters": cluster_findings,
            "road_disruption": {"blocked": blocked_count, "restricted": restricted_count, "total": len(edges)},
            "summary": summary,
        }


class SpatialReasoningAgent:
    """Agent 3: Executes photogrammetric georeferencing, MPE evaluation, and route accessibility."""

    name = "Spatial Reasoning Agent"

    def run(
        self,
        scenario: dict[str, Any],
        frames: list[dict[str, Any]],
        cluster_findings: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        intrinsics = CameraIntrinsics.from_dict(scenario["intrinsics"])
        georef_records: list[dict[str, Any]] = []
        enriched_frames: list[dict[str, Any]] = []

        for frame in frames:
            telemetry = UAVTelemetry.from_dict(frame["telemetry"])
            footprint = compute_ground_footprint(telemetry, intrinsics)
            enriched_dets: list[dict[str, Any]] = []

            for det in frame["detections"]:
                bbox = BoundingBox.from_dict(det["bbox"])
                geo = georeference_bbox(bbox, telemetry, intrinsics, anchor="bottom_center")
                record = {
                    **det,
                    "lat": geo["lat"],
                    "lon": geo["lon"],
                    "ground_elevation_m": geo["ground_elevation_m"],
                    "slant_range_m": geo["slant_range_m"],
                    "estimated_uncertainty_m": geo["estimated_uncertainty_m"],
                    "anchor_px": geo["anchor_px"],
                    "uav_lat": telemetry.lat,
                    "uav_lon": telemetry.lon,
                    "uav_alt_m": telemetry.altitude_m,
                }
                enriched_dets.append(record)
                georef_records.append(record)

            enriched_frames.append(
                {
                    **frame,
                    "footprint": footprint,
                    "detections": enriched_dets,
                }
            )

        accuracy = evaluate_georeferencing_accuracy(georef_records, target_mpe_m=10.0)

        # Compute representative centroid per cluster from georeferenced records & run accessibility
        accessibility_by_cluster: dict[str, dict[str, Any]] = {}
        for cid, bucket in cluster_findings.items():
            pts = [r for r in georef_records if r["cluster_id"] == cid]
            if pts:
                clat = sum(p["lat"] for p in pts) / len(pts)
                clon = sum(p["lon"] for p in pts) / len(pts)
            else:
                clat = scenario["origin"]["lat"]
                clon = scenario["origin"]["lon"]
            bucket["centroid"] = {"lat": round(clat, 7), "lon": round(clon, 7)}
            access = evaluate_accessibility(
                clat,
                clon,
                scenario["depots"],
                scenario["facilities"],
                scenario["road_network"],
            )
            accessibility_by_cluster[cid] = access

        summary = (
            f"Georeferenced {len(georef_records)} detections using UAV GNSS + gimbal orientation + "
            f"pinhole intrinsics. Mean Positional Error = {accuracy['mean_positional_error_m']} m "
            f"(target <= {accuracy['target_mpe_m']} m: {'PASS' if accuracy['meets_target'] else 'FAIL'}). "
            f"Computed Dijkstra accessible routes across {len(accessibility_by_cluster)} sectors."
        )
        return {
            "frames": enriched_frames,
            "georef_records": georef_records,
            "accuracy": accuracy,
            "accessibility": accessibility_by_cluster,
            "summary": summary,
        }


class PrioritisationAgent:
    """Agent 4: Ranks disaster sectors with explainable multi-factor urgency scoring."""

    name = "Prioritisation Agent"

    def run(
        self,
        cluster_findings: dict[str, dict[str, Any]],
        accessibility: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        ranked: list[dict[str, Any]] = []

        for cid, bucket in cluster_findings.items():
            acc = accessibility[cid]
            trapped = bucket["trapped_people"]
            # Normalized sub-scores [0..1]
            life_safety = min(1.0, trapped / 10.0)
            severity = bucket["max_severity"]
            isolation = acc["isolation_penalty"]
            pop_risk = min(1.0, bucket["population_exposed"] / 350.0)

            urgency = round(
                100.0 * (0.40 * life_safety + 0.25 * severity + 0.20 * isolation + 0.15 * pop_risk),
                1,
            )
            if urgency >= 70.0:
                tier = "P1 — CRITICAL"
            elif urgency >= 45.0:
                tier = "P2 — HIGH"
            else:
                tier = "P3 — MODERATE"

            factors = [
                {"factor": "Stranded / Trapped Persons", "value": f"{trapped} people", "contribution": round(40.0 * life_safety, 1)},
                {"factor": "Structural / Hazard Severity", "value": f"{round(severity * 100)}%", "contribution": round(25.0 * severity, 1)},
                {"factor": "Access Isolation Penalty", "value": acc["accessibility_status"], "contribution": round(20.0 * isolation, 1)},
                {"factor": "Exposed Population Density", "value": f"{bucket['population_exposed']} residents", "contribution": round(15.0 * pop_risk, 1)},
            ]

            rationale = (
                f"{bucket['name']} scored {urgency}/100 ({tier}): "
                f"{trapped} trapped/stranded persons, severity {round(severity * 100)}%, "
                f"access status {acc['accessibility_status']}, and {bucket['population_exposed']} exposed residents."
            )

            ranked.append(
                {
                    "cluster_id": cid,
                    "name": bucket["name"],
                    "centroid": bucket["centroid"],
                    "urgency_score": urgency,
                    "priority_tier": tier,
                    "trapped_people": trapped,
                    "population_exposed": bucket["population_exposed"],
                    "damaged_buildings": bucket["damaged_buildings"],
                    "flood_depth_m": bucket["flood_depth_m"],
                    "hyperspectral_index": bucket["hyperspectral_index"],
                    "accessibility": acc,
                    "factors": factors,
                    "rationale": rationale,
                }
            )

        ranked.sort(key=lambda item: item["urgency_score"], reverse=True)
        for idx, item in enumerate(ranked, start=1):
            item["rank"] = idx

        top = ranked[0] if ranked else None
        summary = (
            f"Ranked {len(ranked)} affected sectors. Top priority: #{1} {top['name']} "
            f"(Score {top['urgency_score']}/100, {top['priority_tier']})."
            if top
            else "No sectors requiring prioritization."
        )
        return {"ranked_sectors": ranked, "summary": summary}


class EmergencyResponsePlanningAgent:
    """Agent 5: Allocates limited teams, boats, ambulances, helicopters, and kits with explainable routes."""

    name = "Emergency Response Planning Agent"

    def run(
        self,
        ranked_sectors: list[dict[str, Any]],
        resources: ResourcePool,
        disaster_type: str,
    ) -> dict[str, Any]:
        remaining = resources.to_dict()
        deployments: list[dict[str, Any]] = []

        for sector in ranked_sectors:
            acc = sector["accessibility"]
            mode = acc["access_mode"]
            route = acc["recommended_route"]
            alloc: dict[str, int] = {
                "rescue_teams": 0,
                "boats": 0,
                "ambulances": 0,
                "helicopters": 0,
                "medical_kits": 0,
            }
            actions: list[str] = []

            # Allocate rescue teams (every priority sector gets up to 2 teams if available)
            wanted_teams = 2 if sector["rank"] == 1 else 1
            take_teams = min(wanted_teams, remaining["rescue_teams"])
            if take_teams > 0:
                alloc["rescue_teams"] = take_teams
                remaining["rescue_teams"] -= take_teams

            # Mode-aware transport allocation
            if mode == "BOAT_OR_HELICOPTER_ONLY":
                if disaster_type in {"Flood", "Cyclone"} and remaining["boats"] > 0:
                    take_boats = min(2 if sector["trapped_people"] >= 6 else 1, remaining["boats"])
                    alloc["boats"] = take_boats
                    remaining["boats"] -= take_boats
                    actions.append(f"Launch {take_boats} motorized NDRF rescue boat(s) over flooded approach")
                if remaining["helicopters"] > 0 and (sector["rank"] == 1 or alloc["boats"] == 0):
                    alloc["helicopters"] = 1
                    remaining["helicopters"] -= 1
                    actions.append("Dispatch 1 utility helicopter for rooftop winch evacuation & triage")
            elif mode == "HIGH_CLEARANCE_4X4_OR_BOAT":
                if remaining["boats"] > 0 and sector["flood_depth_m"] >= 0.7:
                    alloc["boats"] = 1
                    remaining["boats"] -= 1
                    actions.append("Deploy 1 inflatable boat + high-clearance 4x4 rescue convoy")
                elif remaining["ambulances"] > 0:
                    alloc["ambulances"] = 1
                    remaining["ambulances"] -= 1
                    actions.append("Stage 1 4x4 ambulance at restricted corridor threshold")
            else:
                if remaining["ambulances"] > 0:
                    take_amb = min(2 if sector["trapped_people"] >= 4 else 1, remaining["ambulances"])
                    alloc["ambulances"] = take_amb
                    remaining["ambulances"] -= take_amb
                    actions.append(f"Route {take_amb} ambulance(s) directly via passable highway link")

            # Medical kits proportional to stranded people
            wanted_kits = max(1, min(4, (sector["trapped_people"] + 2) // 3))
            take_kits = min(wanted_kits, remaining["medical_kits"])
            if take_kits > 0:
                alloc["medical_kits"] = take_kits
                remaining["medical_kits"] -= take_kits

            hospital = acc.get("nearest_hospital")
            shelter = acc.get("nearest_shelter")
            evac_target = (
                f"{hospital['name']} ({hospital['distance_m']} m)"
                if hospital and sector["trapped_people"] > 0
                else (f"{shelter['name']} ({shelter['distance_m']} m)" if shelter else "Nearest Forward Aid Post")
            )

            explainable_why = (
                f"Assigned {alloc['rescue_teams']} rescue team(s), {alloc['boats']} boat(s), "
                f"{alloc['ambulances']} ambulance(s), {alloc['helicopters']} helicopter(s), and "
                f"{alloc['medical_kits']} medical kit(s). Rationale: {sector['rationale']} "
                f"Routing: {acc['explanation']} Evacuate casualties to {evac_target}."
            )

            deployments.append(
                {
                    "rank": sector["rank"],
                    "cluster_id": sector["cluster_id"],
                    "sector_name": sector["name"],
                    "priority_tier": sector["priority_tier"],
                    "urgency_score": sector["urgency_score"],
                    "access_mode": mode,
                    "depot_name": route["depot"]["name"] if route.get("depot") else "Forward Staging",
                    "route_waypoints": route.get("waypoints", []),
                    "route_distance_m": route.get("distance_m", 0.0),
                    "eta_min": route.get("eta_min", 0.0),
                    "edge_names": route.get("edge_names", []),
                    "allocated_assets": alloc,
                    "recommended_actions": actions or ["Maintain drone overwatch & standby ground crew"],
                    "evacuation_destination": evac_target,
                    "explanation": explainable_why,
                }
            )

        summary = (
            f"Generated {len(deployments)} explainable deployment plans. "
            f"Unallocated reserve: {remaining['rescue_teams']} teams, {remaining['boats']} boats, "
            f"{remaining['ambulances']} ambulances, {remaining['helicopters']} helicopters, "
            f"{remaining['medical_kits']} medical kits."
        )
        return {
            "deployments": deployments,
            "remaining_resources": remaining,
            "summary": summary,
        }


def run_agentic_pipeline(
    scenario: dict[str, Any],
    resources: ResourcePool | None = None,
    conf_threshold: float = 0.75,
    edge_profile_id: str = "edge_jetson_int8",
) -> dict[str, Any]:
    """Execute the full 5-agent collaborative pipeline end-to-end."""
    t_start = time.perf_counter()
    active_resources = resources or ResourcePool.from_dict(scenario["default_resources"])
    agent_trace: list[dict[str, Any]] = []

    # Step 1: Image Interpretation Agent
    a1 = ImageInterpretationAgent()
    r1 = a1.run(scenario, conf_threshold=conf_threshold, edge_profile_id=edge_profile_id)
    agent_trace.append({
        "step": 1,
        "agent": a1.name,
        "role": "Multimodal Detection & ISRO Sensor Fusion",
        "handoff_to": DamageAnalysisAgent.name,
        "summary": r1["summary"],
        "metrics": {
            "unique_objects": len(r1["unique_targets"]),
            "frame_observations": sum(len(f["detections"]) for f in r1["frames"]),
            "fps": r1["edge_telemetry"]["fps"],
        },
    })

    # Step 2: Damage Analysis Agent
    a2 = DamageAnalysisAgent()
    r2 = a2.run(scenario, r1["unique_targets"])
    agent_trace.append({
        "step": 2,
        "agent": a2.name,
        "role": "Structural Severity & Road Disruption Assessment",
        "handoff_to": SpatialReasoningAgent.name,
        "summary": r2["summary"],
        "metrics": r2["road_disruption"],
    })

    # Step 3: Spatial Reasoning Agent
    a3 = SpatialReasoningAgent()
    r3 = a3.run(scenario, r1["frames"], r2["clusters"])
    agent_trace.append({
        "step": 3,
        "agent": a3.name,
        "role": "Photogrammetric Georeferencing & Dijkstra Access Routing",
        "handoff_to": PrioritisationAgent.name,
        "summary": r3["summary"],
        "metrics": {
            "mean_positional_error_m": r3["accuracy"]["mean_positional_error_m"],
            "meets_10m_target": r3["accuracy"]["meets_target"],
            "georeferenced_records": len(r3["georef_records"]),
        },
    })

    # Step 4: Prioritisation Agent
    a4 = PrioritisationAgent()
    r4 = a4.run(r2["clusters"], r3["accessibility"])
    agent_trace.append({
        "step": 4,
        "agent": a4.name,
        "role": "Multi-Factor Risk & Urgency Scoring",
        "handoff_to": EmergencyResponsePlanningAgent.name,
        "summary": r4["summary"],
        "metrics": {
            "sectors_ranked": len(r4["ranked_sectors"]),
            "top_score": r4["ranked_sectors"][0]["urgency_score"] if r4["ranked_sectors"] else 0.0,
        },
    })

    # Step 5: Emergency Response Planning Agent
    a5 = EmergencyResponsePlanningAgent()
    r5 = a5.run(r4["ranked_sectors"], active_resources, scenario["disaster_type"])
    agent_trace.append({
        "step": 5,
        "agent": a5.name,
        "role": "Constrained Resource Allocation & Explainable Dispatch",
        "handoff_to": "Command Dashboard & GeoJSON/CSV Export",
        "summary": r5["summary"],
        "metrics": {
            "deployments_issued": len(r5["deployments"]),
            "remaining_teams": r5["remaining_resources"]["rescue_teams"],
        },
    })

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return {
        "scenario": {
            "id": scenario["id"],
            "title": scenario["title"],
            "disaster_type": scenario["disaster_type"],
            "location": scenario["location"],
            "origin": scenario["origin"],
            "intrinsics": scenario["intrinsics"],
            "satellite": scenario["satellite"],
            "road_network": scenario["road_network"],
            "facilities": scenario["facilities"],
            "depots": scenario["depots"],
        },
        "config": {
            "conf_threshold": conf_threshold,
            "edge_profile_id": edge_profile_id,
            "resources": active_resources.to_dict(),
        },
        "edge_telemetry": r1["edge_telemetry"],
        "class_counts": r1["class_counts"],
        "frames": r3["frames"],
        "georef_records": r3["georef_records"],
        "accuracy": r3["accuracy"],
        "ranked_sectors": r4["ranked_sectors"],
        "deployments": r5["deployments"],
        "remaining_resources": r5["remaining_resources"],
        "agent_trace": agent_trace,
        "pipeline_latency_ms": elapsed_ms,
    }
