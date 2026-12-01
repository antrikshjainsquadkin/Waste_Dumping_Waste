"""Zone Management for Open-Ground and Dustbin Polygons."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

from app.common_types import BoundingBox

logger = logging.getLogger(__name__)


class DetectionZone:
    """Represents a geometric polygon zone (open-ground or bin receptacle)."""

    def __init__(
        self,
        zone_id: str,
        zone_type: str,  # 'ground' or 'bin'
        polygon: List[List[float]],  # [[x1, y1], [x2, y2], ...]
        is_normalized: bool = True,
        description: str = "",
        calibrated: bool = False,
    ) -> None:
        self.zone_id = zone_id
        self.zone_type = zone_type.lower()
        self.polygon_coords = polygon
        self.is_normalized = is_normalized
        self.description = description
        self.calibrated = bool(calibrated)

    def is_valid_geometry(self) -> Tuple[bool, str]:
        """Validate polygon vertex count, bounds, and non-zero area."""
        if not self.polygon_coords or len(self.polygon_coords) < 3:
            return False, f"Zone '{self.zone_id}' has fewer than 3 vertices"
        pts = []
        for pt in self.polygon_coords:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                return False, f"Zone '{self.zone_id}' has malformed vertex {pt}"
            x, y = float(pt[0]), float(pt[1])
            if self.is_normalized and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return False, f"Zone '{self.zone_id}' normalized vertex ({x}, {y}) out of [0.0, 1.0]"
            pts.append([x * 1000.0, y * 1000.0] if self.is_normalized else [x, y])
        area = float(cv2.contourArea(np.array(pts, dtype=np.float32)))
        if area <= 1.0:
            return False, f"Zone '{self.zone_id}' has degenerate zero area"
        return True, "OK"

    def contains_point(self, pt: Tuple[float, float], frame_w: int, frame_h: int) -> bool:
        """Check if point (x, y) falls inside the polygon."""
        if not self.polygon_coords or len(self.polygon_coords) < 3:
            return False

        poly_pts = []
        for x, y in self.polygon_coords:
            if self.is_normalized:
                poly_pts.append([x * frame_w, y * frame_h])
            else:
                poly_pts.append([x, y])

        poly_np = np.array(poly_pts, dtype=np.int32)
        dist = cv2.pointPolygonTest(poly_np, (float(pt[0]), float(pt[1])), measureDist=False)
        return dist >= 0

    def contains_box(self, bbox: BoundingBox, frame_w: int, frame_h: int) -> bool:
        """Check if bounding box touches zone.
        For ground contact, the bottom-center of the object touches the ground.
        For receptacle/bin zones, require both bottom-center and object center
        to fall within the receptacle boundary to verify physical placement inside.
        """
        bottom_center = ((bbox.x1 + bbox.x2) / 2.0, bbox.y2)
        if self.zone_type == "bin":
            return (
                self.contains_point(bottom_center, frame_w, frame_h)
                and self.contains_point(bbox.center, frame_w, frame_h)
            )
        return self.contains_point(bottom_center, frame_w, frame_h)


class ZoneManager:
    """Loads and manages configurable zones from YAML file."""

    EXCLUSION_ZONE_TYPES = {"exclude", "raised_surface", "furniture"}

    def __init__(self, config_path: str | Path, source_key: Optional[str] = None) -> None:
        self.config_path = Path(config_path)
        self.source_key = str(source_key) if source_key is not None else None
        self.zones: Dict[str, DetectionZone] = {}
        self.has_visible_floor: bool = True
        self.load_zones()

    def _select_camera_profile(self, data: dict) -> Optional[dict]:
        if not self.source_key:
            return None
        cam_profiles = data.get("camera_zones", {})
        if not isinstance(cam_profiles, dict):
            return None
        if self.source_key in cam_profiles:
            return cam_profiles[self.source_key]
        src_name = Path(self.source_key).name
        if src_name in cam_profiles:
            return cam_profiles[src_name]
        return None

    def load_zones(self) -> None:
        """Load zone definitions from YAML."""
        self.zones.clear()
        self.has_visible_floor = True
        if not self.config_path.is_file():
            logger.warning("Zone config %s not found. Using default open-ground.", self.config_path)
            self._create_default_zones()
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            profile = self._select_camera_profile(data)
            if isinstance(profile, dict):
                self.has_visible_floor = bool(profile.get("visible_floor", True))
                raw_zones = profile.get("zones", {})
                if not self.has_visible_floor:
                    logger.warning(
                        "Camera '%s' marked visible_floor=false in %s (open-ground littering not calibrated).",
                        self.source_key,
                        self.config_path,
                    )
            else:
                raw_zones = data.get("zones", {})

            for zid, zdata in (raw_zones or {}).items():
                zone = DetectionZone(
                    zone_id=zdata.get("zone_id", zid),
                    zone_type=zdata.get("zone_type", "ground"),
                    polygon=zdata.get("polygon", []),
                    is_normalized=zdata.get("is_normalized", True),
                    description=zdata.get("description", ""),
                    calibrated=zdata.get("calibrated", False),
                )
                valid_geom, reason = zone.is_valid_geometry()
                if not valid_geom:
                    logger.error("Skipping invalid zone configuration: %s", reason)
                    continue
                if zone.zone_type == "bin" and not zone.calibrated:
                    logger.warning(
                        "Bin zone '%s' is not marked calibrated=true in %s (deployment calibration: NEEDS_HUMAN).",
                        zone.zone_id,
                        self.config_path,
                    )
                self.zones[zone.zone_id] = zone
            if self.has_visible_floor and not any(z.zone_type == "ground" for z in self.zones.values()):
                logger.warning("No valid ground zone loaded from %s; adding default open-ground.", self.config_path)
                self._create_default_zones()
            logger.info("Loaded %d zones from %s", len(self.zones), self.config_path)
        except Exception as e:
            logger.error("Error loading zones from %s: %s", self.config_path, e)
            self._create_default_zones()

    def _create_default_zones(self) -> None:
        """Fallback default ground zone covering bottom 75% of view."""
        self.zones["open_ground_default"] = DetectionZone(
            zone_id="open_ground_default",
            zone_type="ground",
            polygon=[[0.0, 0.25], [1.0, 0.25], [1.0, 1.0], [0.0, 1.0]],
            is_normalized=True,
            description="Default floor/ground polygon",
        )

    def find_matching_bin(self, bbox: BoundingBox, frame_w: int, frame_h: int) -> Optional[DetectionZone]:
        """Check if bbox enters any bin zone."""
        for zone in self.zones.values():
            if zone.zone_type == "bin" and zone.contains_box(bbox, frame_w, frame_h):
                return zone
        return None

    def is_in_ground_zone(self, bbox: BoundingBox, frame_w: int, frame_h: int) -> Tuple[bool, Optional[str]]:
        """Check if bbox bottom-center is on a configured ground zone and outside raised-surface exclusions."""
        if not getattr(self, "has_visible_floor", True):
            return False, None
        for zone in self.zones.values():
            if zone.zone_type in getattr(self, "EXCLUSION_ZONE_TYPES", {"exclude", "raised_surface", "furniture"}) and zone.contains_box(bbox, frame_w, frame_h):
                return False, None
        for zone in self.zones.values():
            if zone.zone_type == "ground" and zone.contains_box(bbox, frame_w, frame_h):
                return True, zone.zone_id
        return False, None

    def has_uncalibrated_bins(self) -> bool:
        """Return True if any configured bin zone is not marked calibrated=true."""
        return any(z.zone_type == "bin" and not z.calibrated for z in self.zones.values())

    def has_uncalibrated_ground(self) -> bool:
        """Return True if no ground zone is marked calibrated=true."""
        ground_zones = [z for z in self.zones.values() if z.zone_type == "ground"]
        return (not ground_zones) or any(not z.calibrated for z in ground_zones)

    def validate_zones(self) -> Tuple[bool, List[str]]:
        """Validate all loaded zones for geometry and bin calibration status."""
        issues: List[str] = []
        for z in self.zones.values():
            ok, msg = z.is_valid_geometry()
            if not ok:
                issues.append(msg)
            if z.zone_type == "bin" and not z.calibrated:
                issues.append(f"Bin zone '{z.zone_id}' is uncalibrated (NEEDS_HUMAN)")
        return len(issues) == 0, issues
