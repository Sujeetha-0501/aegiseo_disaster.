"""Secure zero-dependency HTTP server and REST API for Disaster Assessment."""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from app import __version__
from app.agents import EDGE_PROFILES, run_agentic_pipeline
from app.datasets import get_all_scenarios, get_scenario
from app.exporter import records_to_csv_str, records_to_geojson_str
from app.georef import (
    compute_ground_footprint,
    georeference_bbox,
    haversine_distance_m,
)
from app.models import (
    BoundingBox,
    CameraIntrinsics,
    ResourcePool,
    UAVTelemetry,
    ValidationError,
    require_float,
    require_str,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"
MAX_BODY_BYTES = 64 * 1024
ALLOWED_STATIC_SUFFIXES = {".html", ".css", ".js", ".svg", ".json", ".png"}


def _safe_float_param(
    query: dict[str, list[str]],
    key: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    raw_list = query.get(key)
    if not raw_list:
        return default
    try:
        val = float(raw_list[0])
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Query parameter '{key}' must be a valid number") from exc
    if val != val or val < minimum or val > maximum:
        raise ValidationError(f"Query parameter '{key}' must be between {minimum} and {maximum}")
    return val


class DisasterRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler with strict input validation, CSP headers, and path confinement."""

    server_version = f"AgenticDisasterAI/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress noisy stderr logs during test runs when server.quiet is set."""
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)

    def _add_security_headers(self, is_api: bool = False) -> None:
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if is_api:
            self.send_header("Cache-Control", "no-store")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._add_security_headers(is_api=True)
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        filename: str | None = None,
        is_api: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            safe_name = "".join(ch for ch in filename if ch.isalnum() or ch in "._-")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
        self._add_security_headers(is_api=is_api)
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "")
        if "application/json" not in content_type.lower():
            raise ValidationError("Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValidationError(f"Request body must be between 1 and {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Malformed JSON payload") from exc
        if not isinstance(parsed, dict):
            raise ValidationError("JSON root must be an object")
        return parsed

    def do_GET(self) -> None:
        """Handle GET API routes and static web assets."""
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "version": __version__})
                return

            if path == "/api/scenarios":
                scenarios = get_all_scenarios()
                items = [
                    {
                        "id": s["id"],
                        "title": s["title"],
                        "disaster_type": s["disaster_type"],
                        "location": s["location"],
                        "default_resources": s["default_resources"],
                        "frame_count": len(s["frames"]),
                    }
                    for s in scenarios.values()
                ]
                self._send_json(
                    HTTPStatus.OK,
                    {"scenarios": items, "edge_profiles": EDGE_PROFILES},
                )
                return

            if path == "/api/assessment":
                scenario_id = (query.get("scenario") or ["godavari_flood"])[0].strip()
                scenario = get_scenario(scenario_id)
                if not scenario:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown scenario id"})
                    return
                conf = _safe_float_param(query, "conf", 0.75, 0.30, 0.99)
                profile = (query.get("profile") or ["edge_jetson_int8"])[0].strip()
                if profile not in EDGE_PROFILES:
                    raise ValidationError("Unknown edge profile id")
                result = run_agentic_pipeline(
                    scenario, conf_threshold=conf, edge_profile_id=profile
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path in {"/api/export/geojson", "/api/export/csv"}:
                scenario_id = (query.get("scenario") or ["godavari_flood"])[0].strip()
                scenario = get_scenario(scenario_id)
                if not scenario:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown scenario id"})
                    return
                conf = _safe_float_param(query, "conf", 0.75, 0.30, 0.99)
                profile = (query.get("profile") or ["edge_jetson_int8"])[0].strip()
                if profile not in EDGE_PROFILES:
                    raise ValidationError("Unknown edge profile id")
                result = run_agentic_pipeline(
                    scenario, conf_threshold=conf, edge_profile_id=profile
                )
                if path.endswith("/geojson"):
                    content = records_to_geojson_str(result["georef_records"], result["scenario"])
                    self._send_bytes(
                        HTTPStatus.OK,
                        content.encode("utf-8"),
                        "application/geo+json; charset=utf-8",
                        filename=f"detections_{scenario_id}.geojson",
                        is_api=True,
                    )
                else:
                    content = records_to_csv_str(result["georef_records"])
                    self._send_bytes(
                        HTTPStatus.OK,
                        content.encode("utf-8"),
                        "text/csv; charset=utf-8",
                        filename=f"detections_{scenario_id}.csv",
                        is_api=True,
                    )
                return

            self._serve_static(path)
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_POST(self) -> None:
        """Handle POST API routes with strict JSON validation."""
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/assessment":
                scenario_id = require_str(body, "scenario_id", default="godavari_flood")
                scenario = get_scenario(scenario_id)
                if not scenario:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown scenario_id"})
                    return
                conf = require_float(body, "conf_threshold", minimum=0.30, maximum=0.99, default=0.75)
                profile = require_str(
                    body,
                    "edge_profile_id",
                    allowed=set(EDGE_PROFILES.keys()),
                    default="edge_jetson_int8",
                )
                res_raw = body.get("resources")
                if res_raw is not None:
                    if not isinstance(res_raw, dict):
                        raise ValidationError("Field 'resources' must be an object")
                    resources = ResourcePool.from_dict(res_raw)
                else:
                    resources = ResourcePool.from_dict(scenario["default_resources"])

                result = run_agentic_pipeline(
                    scenario,
                    resources=resources,
                    conf_threshold=conf,
                    edge_profile_id=profile,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/georeference":
                tel_raw = body.get("telemetry")
                int_raw = body.get("intrinsics")
                bbox_raw = body.get("bbox")
                if not isinstance(tel_raw, dict) or not isinstance(int_raw, dict) or not isinstance(bbox_raw, dict):
                    raise ValidationError("Fields 'telemetry', 'intrinsics', and 'bbox' must be objects")

                telemetry = UAVTelemetry.from_dict(tel_raw)
                intrinsics = CameraIntrinsics.from_dict(int_raw)
                bbox = BoundingBox.from_dict(bbox_raw)
                anchor = require_str(body, "anchor", allowed={"bottom_center", "center"}, default="bottom_center")

                geo = georeference_bbox(bbox, telemetry, intrinsics, anchor=anchor)
                footprint = compute_ground_footprint(telemetry, intrinsics)

                error_m: float | None = None
                if "gt_lat" in body and "gt_lon" in body and body["gt_lat"] is not None and body["gt_lon"] is not None:
                    gt_lat = require_float(body, "gt_lat", minimum=-89.9, maximum=89.9)
                    gt_lon = require_float(body, "gt_lon", minimum=-180.0, maximum=180.0)
                    error_m = round(haversine_distance_m(geo["lat"], geo["lon"], gt_lat, gt_lon), 2)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "georeferenced": geo,
                        "footprint": footprint,
                        "positional_error_m": error_m,
                        "within_10m_target": (error_m <= 10.0) if error_m is not None else None,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "API endpoint not found"})
        except ValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _serve_static(self, url_path: str) -> None:
        """Serve static assets strictly confined inside STATIC_DIR."""
        rel_path = "index.html" if url_path in {"", "/"} else url_path.lstrip("/")
        if "\\" in rel_path or ".." in rel_path:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied"})
            return

        static_root = STATIC_DIR.resolve()
        candidate = (static_root / rel_path).resolve()
        if not candidate.is_relative_to(static_root):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied"})
            return
        if not candidate.is_file() or candidate.suffix.lower() not in ALLOWED_STATIC_SUFFIXES:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Resource not found"})
            return

        ctype, _ = mimetypes.guess_type(str(candidate))
        content_type = f"{ctype or 'application/octet-stream'}; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), content_type, is_api=False)


def create_server(host: str = "127.0.0.1", port: int = 8000, quiet: bool = False) -> ThreadingHTTPServer:
    """Create and configure the ThreadingHTTPServer instance."""
    srv = ThreadingHTTPServer((host, port), DisasterRequestHandler)
    srv.quiet = quiet  # type: ignore[attr-defined]
    return srv


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the HTTP server and block until interrupted."""
    srv = create_server(host=host, port=port, quiet=False)
    print(f"Agentic Disaster Assessment System listening on http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        srv.server_close()
