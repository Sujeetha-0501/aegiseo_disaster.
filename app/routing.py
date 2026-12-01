"""Spatial reasoning and road-network accessibility routing."""

from __future__ import annotations

import heapq
from typing import Any

from app.georef import haversine_distance_m


def find_nearest_node(
    lat: float,
    lon: float,
    nodes: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the closest road-network node to a geographic coordinate."""
    best_node = None
    best_dist = float("inf")
    for node in nodes:
        d = haversine_distance_m(lat, lon, float(node["lat"]), float(node["lon"]))
        if d < best_dist:
            best_dist = d
            best_node = node
    return best_node


def _dijkstra_path(
    start_id: str,
    goal_id: str,
    nodes_by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    allowed_statuses: set[str],
) -> dict[str, Any] | None:
    """Compute shortest-time/distance path over road edges matching allowed_statuses."""
    adjacency: dict[str, list[tuple[str, float, float, dict[str, Any]]]] = {
        nid: [] for nid in nodes_by_id
    }
    for edge in edges:
        if edge["status"] not in allowed_statuses:
            continue
        u = edge["from_node"]
        v = edge["to_node"]
        if u not in nodes_by_id or v not in nodes_by_id:
            continue
        length_m = float(edge.get("length_m") or haversine_distance_m(
            nodes_by_id[u]["lat"],
            nodes_by_id[u]["lon"],
            nodes_by_id[v]["lat"],
            nodes_by_id[v]["lon"],
        ))
        speed_kmh = max(5.0, float(edge.get("speed_kmh", 35.0)))
        if edge["status"] == "restricted":
            speed_kmh = min(speed_kmh, 15.0)
        travel_min = (length_m / 1000.0) / speed_kmh * 60.0
        adjacency[u].append((v, travel_min, length_m, edge))
        adjacency[v].append((u, travel_min, length_m, edge))

    # Dijkstra keyed on travel time (minutes)
    dist_min: dict[str, float] = {start_id: 0.0}
    dist_m: dict[str, float] = {start_id: 0.0}
    prev: dict[str, tuple[str, dict[str, Any]]] = {}
    heap: list[tuple[float, str]] = [(0.0, start_id)]

    while heap:
        cur_t, cur = heapq.heappop(heap)
        if cur == goal_id:
            break
        if cur_t > dist_min.get(cur, float("inf")):
            continue
        for nxt, edge_t, edge_len, edge_obj in adjacency.get(cur, []):
            cand_t = cur_t + edge_t
            if cand_t < dist_min.get(nxt, float("inf")):
                dist_min[nxt] = cand_t
                dist_m[nxt] = dist_m[cur] + edge_len
                prev[nxt] = (cur, edge_obj)
                heapq.heappush(heap, (cand_t, nxt))

    if goal_id not in dist_min:
        return None

    node_path: list[str] = []
    edge_path: list[dict[str, Any]] = []
    cur = goal_id
    while cur != start_id:
        node_path.append(cur)
        parent, edge_obj = prev[cur]
        edge_path.append(edge_obj)
        cur = parent
    node_path.append(start_id)
    node_path.reverse()
    edge_path.reverse()

    waypoints = [
        {"id": nid, "lat": nodes_by_id[nid]["lat"], "lon": nodes_by_id[nid]["lon"]}
        for nid in node_path
    ]
    return {
        "node_ids": node_path,
        "edge_ids": [e["id"] for e in edge_path],
        "edge_names": [e["name"] for e in edge_path],
        "waypoints": waypoints,
        "distance_m": round(dist_m[goal_id], 1),
        "eta_min": round(dist_min[goal_id], 1),
        "uses_restricted": any(e["status"] == "restricted" for e in edge_path),
    }


def evaluate_accessibility(
    target_lat: float,
    target_lon: float,
    depots: list[dict[str, Any]],
    facilities: list[dict[str, Any]],
    road_network: dict[str, Any],
) -> dict[str, Any]:
    """Determine road accessibility from depots and nearest critical facilities."""
    nodes = road_network.get("nodes", [])
    edges = road_network.get("edges", [])
    nodes_by_id = {n["id"]: n for n in nodes}

    target_node = find_nearest_node(target_lat, target_lon, nodes)
    blocked_edges = [e["name"] for e in edges if e["status"] == "blocked"]

    best_passable = None
    best_restricted = None
    nearest_depot_direct = None
    min_direct_m = float("inf")

    for depot in depots:
        direct_m = haversine_distance_m(target_lat, target_lon, depot["lat"], depot["lon"])
        if direct_m < min_direct_m:
            min_direct_m = direct_m
            nearest_depot_direct = depot

        if not target_node:
            continue
        depot_node = find_nearest_node(depot["lat"], depot["lon"], nodes)
        if not depot_node:
            continue

        path_clean = _dijkstra_path(
            depot_node["id"], target_node["id"], nodes_by_id, edges, {"passable"}
        )
        if path_clean and (
            best_passable is None or path_clean["eta_min"] < best_passable["eta_min"]
        ):
            best_passable = {**path_clean, "depot": depot}

        path_4x4 = _dijkstra_path(
            depot_node["id"],
            target_node["id"],
            nodes_by_id,
            edges,
            {"passable", "restricted"},
        )
        if path_4x4 and (
            best_restricted is None or path_4x4["eta_min"] < best_restricted["eta_min"]
        ):
            best_restricted = {**path_4x4, "depot": depot}

    # Nearest functional hospital & shelter
    nearest_hospital = None
    best_hosp_m = float("inf")
    nearest_shelter = None
    best_shelter_m = float("inf")

    for fac in facilities:
        if fac.get("status") == "offline":
            continue
        d_m = haversine_distance_m(target_lat, target_lon, fac["lat"], fac["lon"])
        if fac["type"] == "hospital" and d_m < best_hosp_m:
            best_hosp_m = d_m
            nearest_hospital = {**fac, "distance_m": round(d_m, 1)}
        elif fac["type"] == "shelter" and d_m < best_shelter_m:
            best_shelter_m = d_m
            nearest_shelter = {**fac, "distance_m": round(d_m, 1)}

    if best_passable:
        return {
            "accessibility_status": "PASSABLE",
            "access_mode": "ROAD_STANDARD",
            "isolation_penalty": 0.0,
            "recommended_route": best_passable,
            "nearest_hospital": nearest_hospital,
            "nearest_shelter": nearest_shelter,
            "blocked_corridors": blocked_edges[:4],
            "explanation": (
                f"Clear road corridor from {best_passable['depot']['name']} via "
                f"{' -> '.join(best_passable['edge_names']) or 'local road'} "
                f"({best_passable['distance_m']} m, ETA {best_passable['eta_min']} min)."
            ),
        }

    if best_restricted:
        return {
            "accessibility_status": "RESTRICTED",
            "access_mode": "HIGH_CLEARANCE_4X4_OR_BOAT",
            "isolation_penalty": 0.55,
            "recommended_route": best_restricted,
            "nearest_hospital": nearest_hospital,
            "nearest_shelter": nearest_shelter,
            "blocked_corridors": blocked_edges[:4],
            "explanation": (
                f"Standard vehicles blocked; passable only via restricted/partially flooded corridor "
                f"from {best_restricted['depot']['name']} ({best_restricted['distance_m']} m, "
                f"ETA {best_restricted['eta_min']} min). 4x4 rescue or boat advised."
            ),
        }

    direct_waypoints = []
    if nearest_depot_direct:
        direct_waypoints = [
            {
                "id": nearest_depot_direct["id"],
                "lat": nearest_depot_direct["lat"],
                "lon": nearest_depot_direct["lon"],
            },
            {"id": "target", "lat": target_lat, "lon": target_lon},
        ]

    return {
        "accessibility_status": "CUT_OFF",
        "access_mode": "BOAT_OR_HELICOPTER_ONLY",
        "isolation_penalty": 1.0,
        "recommended_route": {
            "depot": nearest_depot_direct,
            "waypoints": direct_waypoints,
            "distance_m": round(min_direct_m, 1) if nearest_depot_direct else 0.0,
            "eta_min": round(max(4.0, (min_direct_m / 1000.0) / 80.0 * 60.0), 1),
            "edge_names": ["Direct Aerial / Waterborne Corridor"],
            "uses_restricted": True,
        },
        "nearest_hospital": nearest_hospital,
        "nearest_shelter": nearest_shelter,
        "blocked_corridors": blocked_edges[:4],
        "explanation": (
            f"All road approaches severed ({', '.join(blocked_edges[:3]) or 'flooded arteries'}). "
            f"Zone is isolated; requires waterborne boat insertion or helicopter airlift from "
            f"{nearest_depot_direct['name'] if nearest_depot_direct else 'forward base'}."
        ),
    }
