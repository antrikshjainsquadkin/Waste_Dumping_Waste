"""Tests for YOLO11m 8-class waste detection model integration and backward compatibility."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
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


class TestWasteDetection8Class(unittest.TestCase):
    """Test suite for the newly deployed 8-class waste detector and rollback compatibility."""

    @classmethod
    def setUpClass(cls):
        cls.model_8class_path = Path("models/waste/waste_detection_yolo11m_8class.pt")
        cls.model_3class_path = Path("models/waste/waste_detection_yolo11m.pt")

    def test_01_model_file_exists_and_sha256(self):
        """Verify the 8-class model file exists and has correct SHA-256."""
        self.assertTrue(self.model_8class_path.is_file(), "8-class model file missing")
        # Instantiate with SHA verification
        detector = WasteDetector(
            model_path=self.model_8class_path,
            verify_sha256=True,
            expected_sha256=EXPECTED_8CLASS_SHA256,
        )
        self.assertEqual(detector.task, "detect")
        self.assertEqual(len(detector.class_names), 8)
        self.assertEqual(detector.class_names, EXPECTED_8CLASS_NAMES)

    def test_02_class_names_and_indices(self):
        """Verify all 8 class names and exact index alignment."""
        expected = {
            0: "biodegradable",
            1: "cardboard",
            2: "clothes",
            3: "electronic",
            4: "glass",
            5: "metal",
            6: "paper",
            7: "plastic",
        }
        detector = WasteDetector(self.model_8class_path, verify_sha256=False)
        self.assertEqual(detector.class_names, expected)
        for idx, name in expected.items():
            self.assertEqual(detector.class_names[idx], name)

    def test_03_identity_category_mapping(self):
        """Verify direct raw 8-class identity mapping."""
        mapping = {name: name for name in EXPECTED_8CLASS_NAMES.values()}
        detector = WasteDetector(
            self.model_8class_path,
            verify_sha256=False,
            category_mapping=mapping,
        )
        for idx, name in EXPECTED_8CLASS_NAMES.items():
            self.assertEqual(detector._map_category(name), name)

    def test_04_custom_category_mapping(self):
        """Verify optional custom category mapping when configured."""
        custom_mapping = {
            "biodegradable": "organic",
            "cardboard": "recyclable",
            "clothes": "residual",
            "electronic": "e-waste",
        }
        detector = WasteDetector(
            self.model_8class_path,
            verify_sha256=False,
            category_mapping=custom_mapping,
        )
        self.assertEqual(detector._map_category("biodegradable"), "organic")
        self.assertEqual(detector._map_category("cardboard"), "recyclable")
        self.assertEqual(detector._map_category("clothes"), "residual")
        self.assertEqual(detector._map_category("electronic"), "e-waste")
        # Unmapped class should default to its raw name
        self.assertEqual(detector._map_category("plastic"), "plastic")

    def test_05_checksum_mismatch_rejection(self):
        """Verify that an invalid expected SHA-256 raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            WasteDetector(
                self.model_8class_path,
                verify_sha256=True,
                expected_sha256="0000000000000000000000000000000000000000000000000000000000000000",
            )
        self.assertIn("checksum mismatch", str(ctx.exception).lower())

    def test_06_unrecognized_checkpoint_rejection(self):
        """Verify that an arbitrary unknown file raises ValueError if verify_sha256 is True."""
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            f.write(b"dummy corrupt model weights")
            temp_path = f.name
        try:
            with self.assertRaises(ValueError) as ctx:
                WasteDetector(temp_path, verify_sha256=True)
            self.assertIn("unrecognized", str(ctx.exception).lower())
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_07_rollback_3class_compatibility(self):
        """Verify that the original 3-class model can still be loaded seamlessly for rollback."""
        self.assertTrue(self.model_3class_path.is_file(), "3-class rollback model missing")
        detector = WasteDetector(
            model_path=self.model_3class_path,
            verify_sha256=True,
            expected_sha256=EXPECTED_3CLASS_SHA256,
        )
        self.assertEqual(detector.task, "detect")
        self.assertEqual(len(detector.class_names), 3)
        self.assertEqual(detector.class_names, EXPECTED_3CLASS_NAMES)

    def test_08_dummy_frame_inference(self):
        """Verify inference runs cleanly on a dummy numpy frame."""
        detector = WasteDetector(self.model_8class_path, confidence_threshold=0.25)
        dummy_frame = np.zeros((416, 416, 3), dtype=np.uint8)
        results = detector.detect(dummy_frame)
        self.assertIsInstance(results, list)
        for det in results:
            self.assertIsInstance(det, Detection)
            self.assertIn(det.class_name, EXPECTED_8CLASS_NAMES.values())
            self.assertGreaterEqual(det.confidence, 0.10)

    def test_09_non_waste_rejection_filter_geometry(self):
        """Verify that non-waste rejection filter rejects person-overlap false positives."""
        detector = WasteDetector(self.model_8class_path, verify_sha256=False)
        person_box = BoundingBox(x1=100, y1=100, x2=200, y2=400)  # person w=100, h=300, area=30000

        # Case A: False detection inside upper cranial zone (y1 in [100, 160])
        cranial_waste = BoundingBox(x1=120, y1=110, x2=180, y2=150)  # area=2400 (rel_area=0.08)
        self.assertTrue(
            detector._is_false_human_detection(cranial_waste, 0.60, [person_box]),
            "Cranial zone detection should be rejected",
        )

        # Case B: Large clothing worn on torso (rel_area >= 0.12, ioa >= 0.70)
        clothing_box = BoundingBox(x1=105, y1=180, x2=195, y2=320)  # w=90, h=140, area=12600, rel=0.42
        self.assertTrue(
            detector._is_false_human_detection(clothing_box, 0.75, [person_box]),
            "Large worn clothing should be rejected",
        )

        # Case C: Discarded object near feet or on ground (small rel_area, outside torso)
        ground_object = BoundingBox(x1=210, y1=380, x2=240, y2=410)  # near person, but disjoint
        self.assertFalse(
            detector._is_false_human_detection(ground_object, 0.50, [person_box]),
            "Ground object outside person body should NOT be rejected",
        )

    def test_10_csv_event_storage_with_8class_labels(self):
        """Verify that confirmed events with 8-class labels write to CSV cleanly."""
        temp_dir = tempfile.mkdtemp()
        temp_csv = Path(temp_dir) / "test_events.csv"
        try:
            storage = CSVEventStorage(temp_csv)
            for idx, cls_name in enumerate(EXPECTED_8CLASS_NAMES.values()):
                event = ConfirmedLitterEvent(
                    event_id=f"test-{cls_name}",
                    event_type=DisposalEventType.OPEN_GROUND_LITTERING,
                    estimated_release_time="2026-11-25 12:00:00",
                    estimated_release_timestamp=1732536000.0,
                    confirmed_at="2026-11-25 12:00:03",
                    confirmed_timestamp=1732536003.0,
                    waste_category=cls_name,
                    waste_confidence=0.88,
                    waste_track_id=f"Waste_{idx + 1}",
                    person_track_id="Person_1",
                    recognized_person="John Doe",
                    attribution_status=AttributionStatus.ATTRIBUTED,
                    recognition_status=RecognitionStatus.IDENTIFIED,
                    ground_zone_id="open_ground_default",
                    video_evidence_path="clip.mp4",
                    face_snapshot_path="snap.jpg",
                )
                success = storage.append_event(event)
                self.assertTrue(success, f"Failed to append event for {cls_name}")

            # Read back and verify all 8 categories
            events = storage.get_all_records()
            self.assertEqual(len(events), 8)
            categories = [e["waste_category"] for e in events]
            self.assertEqual(categories, list(EXPECTED_8CLASS_NAMES.values()))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_11_rejection_stats_counters(self):
        """Verify structured rejection statistics tracking and counter resets."""
        detector = WasteDetector(self.model_8class_path, verify_sha256=False)
        stats = detector.get_rejection_stats()
        expected_keys = {
            "unknown_class",
            "oversized",
            "human_head_face",
            "human_full_body",
            "human_large_clothing",
            "duplicate",
        }
        self.assertEqual(set(stats.keys()), expected_keys)
        for v in stats.values():
            self.assertEqual(v, 0)

        # Test classify human rejection
        person_box = BoundingBox(x1=100, y1=50, x2=200, y2=350)
        cranial_waste = BoundingBox(x1=120, y1=55, x2=160, y2=110)
        rej_head = detector._classify_human_rejection(cranial_waste, 0.70, "plastic", [person_box])
        self.assertEqual(rej_head, "head_face")

        full_body = BoundingBox(x1=98, y1=48, x2=202, y2=352)
        rej_body = detector._classify_human_rejection(full_body, 0.85, "paper", [person_box])
        self.assertEqual(rej_body, "full_body")

        large_shirt = BoundingBox(x1=110, y1=160, x2=190, y2=250)  # w=80, h=90, area=7200, rel_area=0.24
        rej_clothing = detector._classify_human_rejection(large_shirt, 0.80, "paper", [person_box])
        self.assertEqual(rej_clothing, "large_clothing")

        detector.reset_rejection_stats()
        stats_reset = detector.get_rejection_stats()
        for v in stats_reset.values():
            self.assertEqual(v, 0)

    def test_12_clothes_class_worn_rejection(self):
        """Verify that 'clothes' detections overlapping a person are rejected as worn clothing."""
        detector = WasteDetector(self.model_8class_path, verify_sha256=False)
        person_box = BoundingBox(x1=100, y1=50, x2=200, y2=350)

        # Worn shirt/jacket classified as 'clothes'
        worn_clothes = BoundingBox(x1=110, y1=140, x2=190, y2=260)
        self.assertTrue(
            detector._is_false_human_detection(worn_clothes, 0.80, [person_box], class_name="clothes"),
            "Worn clothing detection on person must be rejected",
        )

        # Discarded clothing on the ground (no person overlap)
        ground_clothes = BoundingBox(x1=300, y1=400, x2=380, y2=450)
        self.assertFalse(
            detector._is_false_human_detection(ground_clothes, 0.80, [person_box], class_name="clothes"),
            "Discarded clothing on ground must NOT be rejected",
        )

    def test_13_hand_held_compact_object_preserved(self):
        """Verify that genuine compact hand-held waste objects are not rejected."""
        detector = WasteDetector(self.model_8class_path, verify_sha256=False)
        person_box = BoundingBox(x1=8.7, y1=134.7, x2=630.4, y2=476.2)  # person from webcam_raw
        bottle_box = BoundingBox(x1=177.98, y1=235.33, x2=257.24, y2=351.97)  # bottle from webcam_raw

        rej = detector._classify_human_rejection(bottle_box, 0.61, "plastic", [person_box])
        self.assertIsNone(rej, "Hand-held plastic bottle must not be rejected by person filter")
        self.assertFalse(
            detector._is_false_human_detection(bottle_box, 0.61, [person_box]),
            "Hand-held plastic bottle must be preserved",
        )


if __name__ == "__main__":
    unittest.main()
