"""GeoJSON (RFC 7946) and formula-safe CSV exporters for detection records."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize potential CSV spreadsheet formula injection in string cells."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def records_to_geojson(
    records: list[dict[str, Any]],
    scenario_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert georeferenced detection records into a valid RFC 7946 FeatureCollection."""
    features: list[dict[str, Any]] = []
    for rec in records:
        bbox = rec.get("bbox", {})
        bbox_list = [bbox.get("x", 0.0), bbox.get("y", 0.0), bbox.get("w", 0.0), bbox.get("h", 0.0)]
        features.append(
            {
                "type": "Feature",
                "id": rec.get("id"),
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        float(rec["lon"]),
                        float(rec["lat"]),
                        float(rec.get("ground_elevation_m", 0.0)),
                    ],
                },
                "properties": {
                    "id": rec.get("id"),
                    "cluster_id": rec.get("cluster_id"),
                    "object_class": rec.get("object_class"),
                    "label": rec.get("label"),
                    "confidence": rec.get("confidence"),
                    "damage_state": rec.get("damage_state"),
                    "bbox_px": bbox_list,
                    "timestamp": rec.get("timestamp"),
                    "frame_index": rec.get("frame_index"),
                    "slant_range_m": rec.get("slant_range_m"),
                    "estimated_uncertainty_m": rec.get("estimated_uncertainty_m"),
                    "sensor_source": rec.get("sensor_source"),
                },
            }
        )

    collection: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    if scenario_meta:
        collection["metadata"] = {
            "scenario_id": scenario_meta.get("id"),
            "title": scenario_meta.get("title"),
            "location": scenario_meta.get("location"),
            "record_count": len(features),
        }
    return collection


def records_to_geojson_str(
    records: list[dict[str, Any]],
    scenario_meta: dict[str, Any] | None = None,
) -> str:
    """Serialize georeferenced detection records as formatted GeoJSON string."""
    return json.dumps(records_to_geojson(records, scenario_meta), indent=2)


def records_to_csv_str(records: list[dict[str, Any]]) -> str:
    """Serialize georeferenced detection records to formula-safe CSV."""
    output = io.StringIO()
    fieldnames = [
        "id",
        "cluster_id",
        "frame_index",
        "timestamp",
        "object_class",
        "label",
        "damage_state",
        "confidence",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "lat",
        "lon",
        "ground_elevation_m",
        "slant_range_m",
        "estimated_uncertainty_m",
        "sensor_source",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for rec in records:
        bbox = rec.get("bbox", {})
        row = {
            "id": sanitize_csv_cell(rec.get("id", "")),
            "cluster_id": sanitize_csv_cell(rec.get("cluster_id", "")),
            "frame_index": rec.get("frame_index", 0),
            "timestamp": sanitize_csv_cell(rec.get("timestamp", "")),
            "object_class": sanitize_csv_cell(rec.get("object_class", "")),
            "label": sanitize_csv_cell(rec.get("label", "")),
            "damage_state": sanitize_csv_cell(rec.get("damage_state", "")),
            "confidence": rec.get("confidence", 0.0),
            "bbox_x": bbox.get("x", 0.0),
            "bbox_y": bbox.get("y", 0.0),
            "bbox_w": bbox.get("w", 0.0),
            "bbox_h": bbox.get("h", 0.0),
            "lat": rec.get("lat", 0.0),
            "lon": rec.get("lon", 0.0),
            "ground_elevation_m": rec.get("ground_elevation_m", 0.0),
            "slant_range_m": rec.get("slant_range_m", 0.0),
            "estimated_uncertainty_m": rec.get("estimated_uncertainty_m", 0.0),
            "sensor_source": sanitize_csv_cell(rec.get("sensor_source", "")),
        }
        writer.writerow(row)
    return output.getvalue()
