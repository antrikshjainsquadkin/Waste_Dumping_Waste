"""Dedicated Waste Detector wrapping the official YOLO11m waste detection checkpoints."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
import numpy as np

from app.common_types import BoundingBox, Detection

if TYPE_CHECKING:
    from ultralytics import YOLO as _YOLO

YOLO = None  # Lazy-loaded in _load_model() while preserving unittest.mock.patch targets

logger = logging.getLogger(__name__)

# Known approved checkpoints:
# 1. Newly trained 8-class deployment model
EXPECTED_8CLASS_SHA256 = "e1ec806ccc7b56c3cab49d217b7d53226790b6a4ebeb8980c06990940341b225"
EXPECTED_8CLASS_NAMES = {
    0: "biodegradable",
    1: "cardboard",
    2: "clothes",
    3: "electronic",
    4: "glass",
    5: "metal",
    6: "paper",
    7: "plastic",
}

# 2. Original 3-class baseline / rollback model
EXPECTED_3CLASS_SHA256 = "9f2d19a7ce386c6dbb95a725e6197f7b6fb699cd601bbeca9407034396f2ad6a"
EXPECTED_3CLASS_NAMES = {0: "organic", 1: "recyclable", 2: "residual"}

# Default constants (pointing to active 3-class baseline / rollback model)
EXPECTED_WASTE_SHA256 = EXPECTED_3CLASS_SHA256
EXPECTED_CLASSES = EXPECTED_3CLASS_NAMES

KNOWN_CHECKPOINTS: Dict[str, Dict[int, str]] = {
    EXPECTED_8CLASS_SHA256: EXPECTED_8CLASS_NAMES,
    EXPECTED_3CLASS_SHA256: EXPECTED_3CLASS_NAMES,
}


class WasteDetector:
    """YOLO11m waste detector supporting 8-class deployment and 3-class rollback checkpoints."""

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.25,
        image_size: int = 416,
        device: str = "cpu",
        verify_sha256: bool = True,
        expected_sha256: Optional[str] = None,
        expected_classes: Optional[Dict[int, str]] = None,
        category_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.device = str(device)
        self.verify_sha256 = verify_sha256
        self.expected_sha256 = expected_sha256.lower() if expected_sha256 else None
        self.expected_classes = expected_classes
        self.category_mapping = category_mapping or {}
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}
        self.task: str = "detect"
        self.rejection_stats: Dict[str, int] = {
            "unknown_class": 0,
            "oversized": 0,
            "human_head_face": 0,
            "human_full_body": 0,
            "human_large_clothing": 0,
            "duplicate": 0,
        }
        self._torch = None
        self._warmed_up: bool = False
        self.last_error: Optional[str] = None
        self.inference_error_count: int = 0
        self.last_rejections: List[Dict[str, object]] = []
        self._load_model()

    def _load_model(self) -> None:
        """Load YOLO11m waste model and verify checksum, task & taxonomy."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Waste detection model not found at: {self.model_path}")

        if self.verify_sha256:
            logger.info("Verifying SHA-256 for waste model checkpoint: %s", self.model_path)
            with open(self.model_path, "rb") as f:
                if hasattr(hashlib, "file_digest"):
                    calc_sha = hashlib.file_digest(f, "sha256").hexdigest().lower()
                else:
                    h = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1048576), b""):
                        h.update(chunk)
                    calc_sha = h.hexdigest().lower()

            if self.expected_sha256:
                if calc_sha != self.expected_sha256:
                    raise ValueError(
                        f"Waste model checksum mismatch! Expected {self.expected_sha256}, got {calc_sha}"
                    )
            else:
                if calc_sha not in KNOWN_CHECKPOINTS:
                    raise ValueError(
                        f"Waste model checksum unrecognized! File SHA-256 {calc_sha} does not match any known approved checkpoint."
                    )
            logger.info("Waste model SHA-256 (%s) verified successfully.", calc_sha)

        logger.info("Loading YOLO11m waste model on device=%s...", self.device)
        global YOLO
        import torch
        if YOLO is None:
            from ultralytics import YOLO as _YOLO
            YOLO = _YOLO

        self._torch = torch
        self.model = YOLO(str(self.model_path))

        # Verify task is 'detect'
        raw_task = getattr(self.model, "task", "detect")
        if isinstance(raw_task, str):
            if raw_task != "detect":
                raise ValueError(f"Invalid model task: expected 'detect', got '{raw_task}'")
            self.task = raw_task
        else:
            self.task = "detect"

        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
        elif hasattr(self.model, "names") and isinstance(self.model.names, (list, tuple)):
            self.class_names = {i: str(v) for i, v in enumerate(self.model.names)}
        elif self.expected_classes:
            self.class_names = dict(self.expected_classes)
        elif "8class" in self.model_path.name:
            self.class_names = dict(EXPECTED_8CLASS_NAMES)
        else:
            self.class_names = dict(EXPECTED_3CLASS_NAMES)

        # Verify expected class names and count if explicitly provided
        if self.expected_classes:
            if self.class_names != self.expected_classes:
                raise ValueError(
                    f"Model classes mismatch! Expected {self.expected_classes}, got {self.class_names}"
                )

        logger.info(
            "WasteDetector loaded successfully. Path=%s, Task=%s, Classes (%d): %s",
            self.model_path,
            self.task,
            len(self.class_names),
            self.class_names,
        )

    def warmup(self) -> float:
        """Run a single dummy inference once to initialize Ultralytics predictor/fusion."""
        if self._warmed_up or self.model is None or self._torch is None:
            return 0.0
        t0 = time.perf_counter()
        dummy = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        try:
            with self._torch.inference_mode():
                self.model.predict(
                    source=dummy,
                    conf=min(self.confidence_threshold, 0.10),
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )
            self._warmed_up = True
        except Exception as e:
            logger.warning("WasteDetector warmup failed: %s", e)
        return time.perf_counter() - t0

    def map_category(self, class_name: str) -> str:
        """Map raw model class name to configured reporting category."""
        return self.category_mapping.get(class_name, class_name)

    def _map_category(self, class_name: str) -> str:
        """Alias for backward/internal compatibility."""
        return self.map_category(class_name)

    def get_rejection_stats(self) -> Dict[str, int]:
        """Return a copy of cumulative candidate rejection counters."""
        return dict(self.rejection_stats)

    def reset_rejection_stats(self) -> None:
        """Reset cumulative candidate rejection counters."""
        for k in self.rejection_stats:
            self.rejection_stats[k] = 0

    def detect(
        self,
        frame: np.ndarray,
        person_boxes: Optional[List[BoundingBox]] = None,
    ) -> List[Detection]:
        """Run waste inference on frame and apply non-waste rejection filter against people."""
        if self.model is None or frame is None or frame.size == 0:
            return []

        # Predict down to 0.10 to feed ByteTrack two-stage matching for occluded items
        if not getattr(self, "_torch", None):
            import torch
            self._torch = torch

        self.last_error = None
        self.last_rejections = []
        predict_conf = min(self.confidence_threshold, 0.10)
        try:
            with self._torch.inference_mode():
                results = self.model.predict(
                    source=frame,
                    conf=predict_conf,
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )
        except Exception as e:
            self.last_error = str(e)
            self.inference_error_count += 1
            logger.error("WasteDetector prediction failed: %s", e)
            return []

        if not results or len(results) == 0:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        fh, fw = frame.shape[:2]
        frame_area = float(fw * fh) if (fw > 0 and fh > 0) else 1.0

        raw_candidates: List[Detection] = []
        if hasattr(boxes, "cls"):
            cls_arr = boxes.cls.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            xyxy_arr = boxes.xyxy.cpu().numpy()
            box_iter = (
                (int(cls_arr[i]), float(conf_arr[i]), xyxy_arr[i])
                for i in range(len(cls_arr))
            )
        else:
            box_iter = (
                (int(b.cls.cpu().numpy()[0]), float(b.conf.cpu().numpy()[0]), b.xyxy.cpu().numpy()[0])
                for b in boxes
            )

        for cls_id, conf, xyxy in box_iter:
            bbox = BoundingBox(
                x1=float(xyxy[0]),
                y1=float(xyxy[1]),
                x2=float(xyxy[2]),
                y2=float(xyxy[3]),
            )
            if cls_id not in self.class_names:
                self.rejection_stats["unknown_class"] += 1
                logger.warning("Rejecting invalid detection: unknown class ID %d not in model taxonomy", cls_id)
                continue

            raw_cname = self.class_names[cls_id]
            cname = self.category_mapping.get(raw_cname, raw_cname)

            # 1. Oversized False Bounding Box Rejection:
            # Candidate waste boxes covering >= 48% of the entire frame area or spanning >= 88% width
            # and >= 60% height represent room/wall/background false alarms, not discrete waste items.
            area_frac = bbox.area / frame_area
            if area_frac >= 0.48 or (bbox.width >= 0.88 * fw and bbox.height >= 0.60 * fh):
                self.rejection_stats["oversized"] += 1
                logger.debug("Rejecting oversized frame-level false detection: box=%s, area_frac=%.2f", bbox, area_frac)
                continue

            # 2. Multi-Phase False Human Detection Rejection
            if person_boxes:
                human_rej = self._classify_human_rejection(bbox, conf, raw_cname, person_boxes)
                if human_rej:
                    self.rejection_stats[f"human_{human_rej}"] += 1
                    reason_map = {
                        "head_face": "HUMAN_FACE_REGION",
                        "full_body": "HUMAN_FULL_BODY",
                        "large_clothing": "HUMAN_CLOTHING",
                    }
                    if len(self.last_rejections) < 20:
                        self.last_rejections.append({
                            "class": cname,
                            "conf": round(conf, 3),
                            "bbox": [round(bbox.x1, 1), round(bbox.y1, 1), round(bbox.x2, 1), round(bbox.y2, 1)],
                            "reason": reason_map.get(human_rej, human_rej),
                        })
                    continue

            raw_candidates.append(Detection(class_id=cls_id, class_name=cname, confidence=conf, bbox=bbox))

        # 3. Class-Aware Duplicate & Containment Suppression:
        # Avoid duplicate tracks for the same physical object while preserving distinct adjacent items
        raw_candidates.sort(key=lambda d: d.confidence, reverse=True)
        detections: List[Detection] = []
        for cand in raw_candidates:
            is_dup = False
            for accepted in detections:
                if accepted.class_id == cand.class_id:
                    iou = cand.bbox.iou(accepted.bbox)
                    ioa1 = cand.bbox.ioa(accepted.bbox)
                    ioa2 = accepted.bbox.ioa(cand.bbox)
                    if iou >= 0.38 or ioa1 >= 0.65 or ioa2 >= 0.65:
                        is_dup = True
                        break
            if not is_dup:
                detections.append(cand)
            else:
                self.rejection_stats["duplicate"] += 1

        return detections

    def _classify_human_rejection(
        self,
        waste_box: BoundingBox,
        confidence: float,
        class_name: str,
        person_boxes: List[BoundingBox],
    ) -> Optional[str]:
        """Classify human false positive rejection into specific categories, or None if preserved."""
        for pbox in person_boxes:
            iou = waste_box.iou(pbox)
            ioa = waste_box.ioa(pbox)
            rel_area = waste_box.area / pbox.area if pbox.area > 0 else 0.0
            ph = pbox.height
            pw = pbox.width

            # 1. Head / Hair / Face / Neck False Positive Rejection:
            # Standard cranial/facial zone (works for full-body and leaning silhouettes) OR
            # upper-body/seated webcam crop (ph/pw < 1.65, where face spans deeper vertically).
            is_within_person_x = (
                waste_box.center[0] >= (pbox.x1 - 25.0)
                and waste_box.center[0] <= (pbox.x2 + 25.0)
            )
            is_standard_head_face = (
                waste_box.y1 <= (pbox.y1 + 0.24 * ph)
                and waste_box.center[1] <= (pbox.y1 + 0.36 * ph)
                and waste_box.y2 <= (pbox.y1 + 0.50 * ph)
                and is_within_person_x
                and ioa >= 0.45
            )
            aspect = (ph / pw) if pw > 0 else 2.0
            is_upper_body_head_face = (
                aspect < 1.65
                and waste_box.y1 <= (pbox.y1 + 0.28 * ph)
                and waste_box.center[1] <= (pbox.y1 + 0.52 * ph)
                and waste_box.y2 <= (pbox.y1 + 0.75 * ph)
                and abs(waste_box.center[0] - pbox.center[0]) <= (0.38 * pw)
                and ioa >= 0.50
            )
            if is_standard_head_face or is_upper_body_head_face:
                logger.debug("Rejecting head/face/hair false positive: box=%s, conf=%.3f", waste_box, confidence)
                return "head_face"

            # 2. Full / Substantial Body match: waste box almost coincides with person box
            if (iou >= 0.35 and ioa >= 0.60 and rel_area >= 0.28) or (ioa >= 0.75 and rel_area >= 0.38):
                logger.debug("Rejecting full body false match: box=%s, iou=%.2f, rel_area=%.2f", waste_box, iou, rel_area)
                return "full_body"

            # 3. Large Torso / Clothing match:
            # Major clothing items (entire shirt, coat, pants, torso patch) spanning significant portion of person area,
            # or detected 'clothes' category significantly overlapping a person
            is_large_clothing = (
                ioa >= 0.70
                and rel_area >= 0.12
                and (waste_box.width >= (0.42 * pw) or rel_area >= 0.20)
            )
            is_worn_clothing_class = (
                class_name.lower() in ("clothes", "clothing")
                and ioa >= 0.40
                and rel_area >= 0.08
            )
            if is_large_clothing or is_worn_clothing_class:
                logger.debug("Rejecting large torso/clothing detection: box=%s, class=%s, rel_area=%.2f", waste_box, class_name, rel_area)
                return "large_clothing"

        # Genuine hand-held items (bottles, bags, cups, wrappers) in the carrying volume
        # (rel_area < 0.20, below cranial zone) are PRESERVED regardless of ioa with person.
        return None

    def _is_false_human_detection(
        self,
        waste_box: BoundingBox,
        confidence: float,
        person_boxes: List[BoundingBox],
        class_name: str = "waste",
    ) -> bool:
        """Reject false positive waste detections caused by person head/hair, full body, or large clothing.

        Preserves genuine hand-held waste objects located in the torso/hand carrying volume.
        """
        return self._classify_human_rejection(waste_box, confidence, class_name, person_boxes) is not None
