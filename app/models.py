"""Data models and strict input validation for disaster assessment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ValidationError(ValueError):
    """Raised when external input fails schema or range validation."""


def require_float(
    data: dict[str, Any],
    key: str,
    minimum: float | None = None,
    maximum: float | None = None,
    default: float | None = None,
) -> float:
    """Extract and validate a finite float from a dictionary."""
    if key not in data or data[key] is None:
        if default is not None:
            val = float(default)
        else:
            raise ValidationError(f"Missing required numeric field: '{key}'")
    else:
        raw = data[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValidationError(f"Field '{key}' must be a number")
        val = float(raw)

    if val != val or val in (float("inf"), float("-inf")):
        raise ValidationError(f"Field '{key}' must be finite")
    if minimum is not None and val < minimum:
        raise ValidationError(f"Field '{key}' must be >= {minimum}")
    if maximum is not None and val > maximum:
        raise ValidationError(f"Field '{key}' must be <= {maximum}")
    return val


def require_int(
    data: dict[str, Any],
    key: str,
    minimum: int | None = None,
    maximum: int | None = None,
    default: int | None = None,
) -> int:
    """Extract and validate an integer from a dictionary."""
    if key not in data or data[key] is None:
        if default is not None:
            val = int(default)
        else:
            raise ValidationError(f"Missing required integer field: '{key}'")
    else:
        raw = data[key]
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValidationError(f"Field '{key}' must be an integer")
        val = int(raw)

    if minimum is not None and val < minimum:
        raise ValidationError(f"Field '{key}' must be >= {minimum}")
    if maximum is not None and val > maximum:
        raise ValidationError(f"Field '{key}' must be <= {maximum}")
    return val


def require_str(
    data: dict[str, Any],
    key: str,
    allowed: set[str] | None = None,
    max_length: int = 128,
    default: str | None = None,
) -> str:
    """Extract and validate a clean string from a dictionary."""
    if key not in data or data[key] is None:
        if default is not None:
            val = default
        else:
            raise ValidationError(f"Missing required string field: '{key}'")
    else:
        raw = data[key]
        if not isinstance(raw, str):
            raise ValidationError(f"Field '{key}' must be a string")
        val = raw.strip()

    if not val:
        raise ValidationError(f"Field '{key}' cannot be empty")
    if len(val) > max_length:
        raise ValidationError(f"Field '{key}' exceeds max length {max_length}")
    if allowed is not None and val not in allowed:
        raise ValidationError(f"Field '{key}' has unsupported value '{val}'")
    return val


@dataclass(frozen=True)
class CameraIntrinsics:
    """Internal camera calibration parameters."""

    focal_length_mm: float = 24.0
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0
    image_width_px: int = 1920
    image_height_px: int = 1080
    cx: float = 960.0
    cy: float = 540.0
    k1: float = -0.02

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraIntrinsics:
        """Build validated CameraIntrinsics from untrusted dict."""
        width = require_int(data, "image_width_px", minimum=64, maximum=16384, default=1920)
        height = require_int(data, "image_height_px", minimum=64, maximum=16384, default=1080)
        return cls(
            focal_length_mm=require_float(data, "focal_length_mm", minimum=1.0, maximum=500.0, default=24.0),
            sensor_width_mm=require_float(data, "sensor_width_mm", minimum=1.0, maximum=100.0, default=36.0),
            sensor_height_mm=require_float(data, "sensor_height_mm", minimum=1.0, maximum=100.0, default=24.0),
            image_width_px=width,
            image_height_px=height,
            cx=require_float(data, "cx", minimum=0.0, maximum=float(width), default=width / 2.0),
            cy=require_float(data, "cy", minimum=0.0, maximum=float(height), default=height / 2.0),
            k1=require_float(data, "k1", minimum=-0.5, maximum=0.5, default=-0.02),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "focal_length_mm": self.focal_length_mm,
            "sensor_width_mm": self.sensor_width_mm,
            "sensor_height_mm": self.sensor_height_mm,
            "image_width_px": self.image_width_px,
            "image_height_px": self.image_height_px,
            "cx": self.cx,
            "cy": self.cy,
            "k1": self.k1,
        }


@dataclass(frozen=True)
class UAVTelemetry:
    """UAV GNSS position and gimbal camera orientation."""

    lat: float
    lon: float
    altitude_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float = 0.0
    ground_elevation_m: float = 0.0
    gnss_hdop: float = 1.1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UAVTelemetry:
        """Build validated UAVTelemetry from untrusted dict."""
        return cls(
            lat=require_float(data, "lat", minimum=-89.9, maximum=89.9),
            lon=require_float(data, "lon", minimum=-180.0, maximum=180.0),
            altitude_m=require_float(data, "altitude_m", minimum=5.0, maximum=5000.0),
            yaw_deg=require_float(data, "yaw_deg", minimum=-360.0, maximum=360.0),
            pitch_deg=require_float(data, "pitch_deg", minimum=-90.0, maximum=-5.0),
            roll_deg=require_float(data, "roll_deg", minimum=-45.0, maximum=45.0, default=0.0),
            ground_elevation_m=require_float(data, "ground_elevation_m", minimum=-100.0, maximum=8848.0, default=0.0),
            gnss_hdop=require_float(data, "gnss_hdop", minimum=0.3, maximum=20.0, default=1.1),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "lat": self.lat,
            "lon": self.lon,
            "altitude_m": self.altitude_m,
            "yaw_deg": self.yaw_deg,
            "pitch_deg": self.pitch_deg,
            "roll_deg": self.roll_deg,
            "ground_elevation_m": self.ground_elevation_m,
            "gnss_hdop": self.gnss_hdop,
        }


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box [x, y, width, height]."""

    x: float
    y: float
    w: float
    h: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoundingBox:
        """Build validated BoundingBox from untrusted dict."""
        return cls(
            x=require_float(data, "x", minimum=0.0, maximum=16384.0),
            y=require_float(data, "y", minimum=0.0, maximum=16384.0),
            w=require_float(data, "w", minimum=1.0, maximum=16384.0),
            h=require_float(data, "h", minimum=1.0, maximum=16384.0),
        )

    def ground_anchor(self, anchor: str = "bottom_center") -> tuple[float, float]:
        """Return pixel anchor point used for ground-plane projection."""
        if anchor == "center":
            return (self.x + self.w / 2.0, self.y + self.h / 2.0)
        return (self.x + self.w / 2.0, self.y + self.h)

    def to_list(self) -> list[float]:
        """Return [x, y, w, h] rounded to 2 decimals."""
        return [round(self.x, 2), round(self.y, 2), round(self.w, 2), round(self.h, 2)]


@dataclass
class ResourcePool:
    """Available emergency response assets."""

    rescue_teams: int = 6
    boats: int = 4
    ambulances: int = 5
    helicopters: int = 2
    medical_kits: int = 12

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResourcePool:
        """Validate resource quantities."""
        return cls(
            rescue_teams=require_int(data, "rescue_teams", minimum=0, maximum=100, default=6),
            boats=require_int(data, "boats", minimum=0, maximum=100, default=4),
            ambulances=require_int(data, "ambulances", minimum=0, maximum=100, default=5),
            helicopters=require_int(data, "helicopters", minimum=0, maximum=50, default=2),
            medical_kits=require_int(data, "medical_kits", minimum=0, maximum=500, default=12),
        )

    def to_dict(self) -> dict[str, int]:
        """Serialize resource pool."""
        return {
            "rescue_teams": self.rescue_teams,
            "boats": self.boats,
            "ambulances": self.ambulances,
            "helicopters": self.helicopters,
            "medical_kits": self.medical_kits,
        }
