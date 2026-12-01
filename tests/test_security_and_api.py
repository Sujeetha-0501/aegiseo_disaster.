"""Security and HTTP API integration tests using real DisasterRequestHandler."""

import io
import json
import unittest
from types import SimpleNamespace

from app.server import DisasterRequestHandler


class _FakeSocket:
    """In-memory socket adapter for testing BaseHTTPRequestHandler without TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args: object, **_kwargs: object) -> io.BytesIO:
        if "r" in mode:
            return self._rfile
        return self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _parse_http_response(raw: bytes) -> tuple[int, dict[str, str], bytes]:
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()
    return status, headers, body


class TestSecurityAndAPI(unittest.TestCase):
    """Exercise HTTP endpoints, security headers, path traversal, and input validation."""

    def _dispatch(
        self,
        method: str,
        path: str,
        body: dict | str | None = None,
        content_type: str = "application/json",
    ) -> tuple[int, dict[str, str], bytes]:
        if body is None:
            payload = b""
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = json.dumps(body).encode("utf-8")

        header_lines = [
            f"{method} {path} HTTP/1.1",
            "Host: 127.0.0.1:8000",
        ]
        if payload:
            header_lines.append(f"Content-Type: {content_type}")
            header_lines.append(f"Content-Length: {len(payload)}")
        raw_req = ("\r\n".join(header_lines) + "\r\n\r\n").encode("utf-8") + payload

        sock = _FakeSocket(raw_req)
        srv = SimpleNamespace(quiet=True)
        DisasterRequestHandler(sock, ("127.0.0.1", 55555), srv)  # type: ignore[arg-type]
        return _parse_http_response(sock._wfile.getvalue())

    def test_security_headers_present_on_index_and_api(self) -> None:
        status, headers, body = self._dispatch("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"AegisEO", body)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertIn("default-src 'self'", headers.get("Content-Security-Policy", ""))

    def test_path_traversal_blocked(self) -> None:
        status, _, _ = self._dispatch("GET", "/../app/server.py")
        self.assertEqual(status, 403)

    def test_health_and_scenarios_endpoints(self) -> None:
        s1, h1, b1 = self._dispatch("GET", "/api/health")
        self.assertEqual(s1, 200)
        self.assertEqual(h1.get("Cache-Control"), "no-store")
        self.assertEqual(json.loads(b1)["status"], "ok")

        s2, _, b2 = self._dispatch("GET", "/api/scenarios")
        self.assertEqual(s2, 200)
        data = json.loads(b2)
        self.assertEqual(len(data["scenarios"]), 3)

    def test_post_assessment_and_exports(self) -> None:
        status, _, body = self._dispatch(
            "POST",
            "/api/assessment",
            {
                "scenario_id": "himalayan_quake",
                "conf_threshold": 0.8,
                "edge_profile_id": "edge_jetson_int8",
                "resources": {
                    "rescue_teams": 3,
                    "boats": 0,
                    "ambulances": 2,
                    "helicopters": 1,
                    "medical_kits": 6,
                },
            },
        )
        self.assertEqual(status, 200)
        parsed = json.loads(body)
        self.assertEqual(parsed["scenario"]["id"], "himalayan_quake")
        self.assertTrue(parsed["accuracy"]["meets_target"])

        gs, _, gb = self._dispatch("GET", "/api/export/geojson?scenario=himalayan_quake")
        self.assertEqual(gs, 200)
        self.assertEqual(json.loads(gb)["type"], "FeatureCollection")

        cs, _, cb = self._dispatch("GET", "/api/export/csv?scenario=himalayan_quake")
        self.assertEqual(cs, 200)
        self.assertIn(b"object_class,label,damage_state", cb)

    def test_post_georeference_and_validation_rejects_bad_inputs(self) -> None:
        status, _, body = self._dispatch(
            "POST",
            "/api/georeference",
            {
                "telemetry": {"lat": 17.0, "lon": 81.0, "altitude_m": 120.0, "yaw_deg": 0.0, "pitch_deg": -90.0},
                "intrinsics": {"focal_length_mm": 24.0, "image_width_px": 1280, "image_height_px": 720, "cx": 640.0, "cy": 360.0},
                "bbox": {"x": 620.0, "y": 310.0, "w": 40.0, "h": 50.0},
                "gt_lat": 17.0,
                "gt_lon": 81.0,
            },
        )
        self.assertEqual(status, 200)
        res = json.loads(body)
        self.assertTrue(res["within_10m_target"])

        bad_status, _, _ = self._dispatch(
            "POST",
            "/api/georeference",
            {
                "telemetry": {"lat": 195.0, "lon": 81.0, "altitude_m": 120.0, "yaw_deg": 0.0, "pitch_deg": -90.0},
                "intrinsics": {},
                "bbox": {"x": 10.0, "y": 10.0, "w": 20.0, "h": 20.0},
            },
        )
        self.assertEqual(bad_status, 400)

        bad_json, _, _ = self._dispatch("POST", "/api/assessment", "{broken-json")
        self.assertEqual(bad_json, 400)


if __name__ == "__main__":
    unittest.main()
