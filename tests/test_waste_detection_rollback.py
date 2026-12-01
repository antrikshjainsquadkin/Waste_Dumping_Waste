"""Tests for YOLO11m 3-class waste detection model restoration and rollback validation."""

import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path
import yaml
import numpy as np

from app.common_types import (
    AttributionStatus,
    BoundingBox,
    ConfirmedLitterEvent,
    Detection,
    DisposalEventType,
    RecognitionStatus,
)
from app.detection.waste_detector import (
    EXPECTED_3CLASS_NAMES,
    EXPECTED_3CLASS_SHA256,
    EXPECTED_8CLASS_NAMES,
    EXPECTED_8CLASS_SHA256,
    WasteDetector,
)
from app.storage.csv_storage import CSVEventStorage


class TestWasteDetectionRollback(unittest.TestCase):
    """Test suite verifying full rollback to the 3-class YOLO11m model."""

    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.model_3class_path = cls.project_root / "models" / "waste" / "waste_detection_yolo11m.pt"
        cls.model_8class_path = cls.project_root / "models" / "waste" / "waste_detection_yolo11m_8class.pt"
        cls.settings_path = cls.project_root / "config" / "settings.yaml"

    def test_01_active_model_3class_verified(self):
        """Verify the active model configuration points to the 3-class model with valid SHA-256."""
        with open(self.settings_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        waste_cfg = cfg["models"]["waste"]
        self.assertEqual(waste_cfg["model_path"], "models/waste/waste_detection_yolo11m.pt")
        self.assertEqual(waste_cfg["expected_sha256"], EXPECTED_3CLASS_SHA256)

        # Category mapping must match 3 classes
        expected_mapping = {
            "organic": "organic",
            "recyclable": "recyclable",
            "residual": "residual",
        }
        self.assertEqual(waste_cfg["category_mapping"], expected_mapping)

        # Instantiate with verified SHA-256
        detector = WasteDetector(
            model_path=self.model_3class_path,
            verify_sha256=True,
            expected_sha256=waste_cfg["expected_sha256"],
            category_mapping=waste_cfg["category_mapping"],
        )
        self.assertEqual(detector.task, "detect")
        self.assertEqual(len(detector.class_names), 3)
        self.assertEqual(detector.class_names, EXPECTED_3CLASS_NAMES)

    def test_02_preserved_8class_checkpoint(self):
        """Verify the 8-class checkpoint is strictly preserved and unharmed."""
        self.assertTrue(self.model_8class_path.is_file(), "8-class checkpoint file missing")
        h = hashlib.sha256()
        with open(self.model_8class_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        calc_sha = h.hexdigest().lower()
        self.assertEqual(
            calc_sha,
            EXPECTED_8CLASS_SHA256,
            "Preserved 8-class checkpoint checksum was modified!",
        )

    def test_03_default_waste_detector_instantiation(self):
        """Verify WasteDetector defaults to the 3-class baseline when instantiated without explicit hash."""
        detector = WasteDetector(self.model_3class_path)
        self.assertEqual(detector.class_names, EXPECTED_3CLASS_NAMES)

    def test_04_category_mapping_resolution(self):
        """Verify category mapping correctly resolves class names for 3-class model."""
        detector = WasteDetector(
            self.model_3class_path,
            verify_sha256=False,
            category_mapping={"organic": "organic_waste", "recyclable": "recyclable_waste", "residual": "landfill"},
        )
        self.assertEqual(detector.map_category("organic"), "organic_waste")
        self.assertEqual(detector.map_category("recyclable"), "recyclable_waste")
        self.assertEqual(detector.map_category("residual"), "landfill")
        self.assertEqual(detector.map_category("unknown"), "unknown")

    def test_05_dummy_frame_inference_3class(self):
        """Verify inference runs cleanly on a dummy numpy frame with 3-class model."""
        detector = WasteDetector(self.model_3class_path, confidence_threshold=0.25)
        dummy_frame = np.zeros((416, 416, 3), dtype=np.uint8)
        results = detector.detect(dummy_frame)
        self.assertIsInstance(results, list)
        for det in results:
            self.assertIsInstance(det, Detection)
            self.assertIn(det.class_name, EXPECTED_3CLASS_NAMES.values())

    def test_06_storage_roundtrip_3class(self):
        """Verify storage correctly serializes and retrieves 3-class events."""
        temp_dir = tempfile.mkdtemp()
        try:
            csv_path = Path(temp_dir) / "events.csv"
            storage = CSVEventStorage(csv_path)

            for idx, cls_name in enumerate(EXPECTED_3CLASS_NAMES.values()):
                event = ConfirmedLitterEvent(
                    event_id=f"evt_rollback_{idx + 1:03d}",
                    event_type=DisposalEventType.OPEN_GROUND_LITTERING,
                    estimated_release_time="2026-11-26 11:29:57",
                    estimated_release_timestamp=1732536000.0,
                    confirmed_at="2026-11-26 11:30:00",
                    confirmed_timestamp=1732536003.0,
                    waste_category=cls_name,
                    waste_confidence=0.85,
                    waste_track_id=f"Waste_{idx + 1}",
                    person_track_id="Person_1",
                    recognized_person="Verified Citizen",
                    attribution_status=AttributionStatus.ATTRIBUTED,
                    recognition_status=RecognitionStatus.IDENTIFIED,
                    ground_zone_id="open_ground_default",
                    video_evidence_path="clip.mp4",
                    face_snapshot_path="snap.jpg",
                )
                success = storage.append_event(event)
                self.assertTrue(success, f"Failed to append event for {cls_name}")

            records = storage.get_all_records()
            self.assertEqual(len(records), 3)
            self.assertEqual([r["waste_category"] for r in records], list(EXPECTED_3CLASS_NAMES.values()))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_07_false_positive_rejection_preserves_held_object(self):
        """Verify human false positive rejection preserves genuine hand-held objects."""
        detector = WasteDetector(self.model_3class_path, verify_sha256=False)
        person_box = BoundingBox(x1=50, y1=50, x2=250, y2=450)

        # 1. Full body match should be rejected
        full_body = BoundingBox(x1=55, y1=55, x2=245, y2=445)
        self.assertTrue(detector._is_false_human_detection(full_body, 0.70, [person_box]))

        # 2. Cranial match should be rejected
        cranial = BoundingBox(x1=100, y1=52, x2=180, y2=110)
        self.assertTrue(detector._is_false_human_detection(cranial, 0.70, [person_box]))

        # 3. Hand-held waste object held at the side should be PRESERVED
        held_bottle = BoundingBox(x1=230, y1=280, x2=275, y2=330)
        self.assertFalse(detector._is_false_human_detection(held_bottle, 0.70, [person_box]))


if __name__ == "__main__":
    unittest.main()
