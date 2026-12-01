"""Dedicated Person Detector using YOLO11 COCO pretrained weights."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import TYPE_CHECKING, List, Optional
import numpy as np

from app.common_types import BoundingBox, Detection

if TYPE_CHECKING:
    from ultralytics import YOLO as _YOLO

YOLO = None  # Lazy-loaded in _load_model() while preserving unittest.mock.patch targets

logger = logging.getLogger(__name__)


class PersonDetector:
    """YOLO11 detector strictly dedicated to detecting people (COCO class 0)."""

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.35,
        image_size: int = 416,
        device: str = "cpu",
        person_class_id: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.device = str(device)
        self.person_class_id = int(person_class_id)
        self.model: Optional[YOLO] = None
        self._torch = None
        self._warmed_up: bool = False
        self._load_model()

    def _load_model(self) -> None:
        """Load YOLO person detector."""
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Person detector checkpoint not found at: {self.model_path}")

        global YOLO
        import torch
        if YOLO is None:
            from ultralytics import YOLO as _YOLO
            YOLO = _YOLO

        self._torch = torch
        logger.info("Loading PersonDetector model from %s on %s...", self.model_path, self.device)
        self.model = YOLO(str(self.model_path))
        cname = self.model.names.get(self.person_class_id, "unknown")
        logger.info("PersonDetector loaded. Target class ID %d is '%s'", self.person_class_id, cname)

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
                    conf=self.confidence_threshold,
                    imgsz=self.image_size,
                    device=self.device,
                    classes=[self.person_class_id],
                    verbose=False,
                )
            self._warmed_up = True
        except Exception as e:
            logger.warning("PersonDetector warmup failed: %s", e)
        return time.perf_counter() - t0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect people in frame, returning only person class detections."""
        if self.model is None or frame is None or frame.size == 0:
            return []

        if self._torch is None:
            import torch
            self._torch = torch

        try:
            with self._torch.inference_mode():
                results = self.model.predict(
                    source=frame,
                    conf=self.confidence_threshold,
                    classes=[self.person_class_id],
                    imgsz=self.image_size,
                    device=self.device,
                    verbose=False,
                )
        except Exception as e:
            logger.error("PersonDetector prediction failed: %s", e)
            return []

        detections: List[Detection] = []
        if not results or len(results) == 0:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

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
            if cls_id != self.person_class_id:
                continue
            bbox = BoundingBox(
                x1=float(xyxy[0]),
                y1=float(xyxy[1]),
                x2=float(xyxy[2]),
                y2=float(xyxy[3]),
            )
            detections.append(Detection(class_id=cls_id, class_name="person", confidence=conf, bbox=bbox))

        return detections
