"""Event attribution and evidence integrity tests for Waste_dumping_v2.

Verifies:
1. Single immutable event_id consistency across event object, video clip, face image, and CSV storage.
2. Attribution isolation: Face recognition searches only within the attributed offender's spatial history,
   preventing bystander face misattribution.
3. Face registry resilience: Auto-healing from reference backup when faces.json is truncated or corrupt.
4. Temporal window extraction: Precise pre-event (5s) and post-event (5s) window bounds.
5. Concurrent event isolation: Distinct events generate distinct immutable IDs and assets without collision.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path: 
    sys.path.insert(0, str(PROJECT_ROOT))

from app.capture.frame_buffer import RollingFrameBuffer
from app.common_types import (
    AttributionStatus,
    BoundingBox,
    ConfirmedLitterEvent,
    DisposalEventType,
    RecognitionStatus,
)
from app.evidence.recorder import EvidenceRecorder
from app.recognition.face_adapter import FaceRecognitionAdapter
from app.storage.csv_storage import CSVEventStorage


class TestEventIntegrity(unittest.TestCase):
    """Test suite ensuring end-to-end evidence coupling and integrity."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.evidence_dir = self.temp_path / "evidence"
        self.csv_path = self.temp_path / "events.csv"
        self.faces_path = self.temp_path / "faces.json"
        self.faces_ref_path = self.temp_path / "faces_reference.json"

        # Populate a reference registry
        sample_registry = {
            "Alice": {"embedding": [1.0] + [0.0] * 511, "enrolled_at": "2026-01-01T00:00:00Z"},
            "Bob": {"embedding": [-1.0] + [0.0] * 511, "enrolled_at": "2026-01-01T00:00:00Z"},
        }
        with open(self.faces_ref_path, "w", encoding="utf-8") as f:
            json.dump(sample_registry, f)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_single_immutable_event_id_coupling(self):
        """Verify event_id binds the event object, video clip, face crop, and CSV row."""
        buffer = RollingFrameBuffer(max_seconds=12.0)
        t_base = 100.0
        for i in range(25):
            f = np.zeros((480, 640, 3), dtype=np.uint8)
            buffer.append(timestamp=t_base + i * 0.4, frame=f, frame_idx=i)

        recorder = EvidenceRecorder(
            evidence_dir=self.evidence_dir,
            frame_buffer=buffer,
            pre_event_seconds=5.0,
            post_event_seconds=5.0,
        )
        storage = CSVEventStorage(csv_path=self.csv_path)

        event_id = "evt_20261119_test_integrity_0001"
        event = ConfirmedLitterEvent(
            event_id=event_id,
            event_type=DisposalEventType.OPEN_GROUND_LITTERING,
            estimated_release_time="2026-11-19T10:00:00.000Z",
            estimated_release_timestamp=t_base + 5.0,
            confirmed_at="2026-11-19T10:00:03.000Z",
            confirmed_timestamp=t_base + 8.0,
            waste_category="residual",
            waste_confidence=0.88,
            waste_track_id="Waste_1",
            person_track_id="Person_1",
            recognized_person="Alice",
            attribution_status=AttributionStatus.ATTRIBUTED,
            recognition_status=RecognitionStatus.IDENTIFIED,
        )

        mock_face_crop = np.full((100, 100, 3), 128, dtype=np.uint8)

        # Schedule and immediately flush clip
        recorder.schedule_clip(event=event, face_crop=mock_face_crop)
        flushed = recorder.flush_all()
        self.assertEqual(len(flushed), 1)

        # 1. Check returned paths carry the event_id
        self.assertIn(event_id, event.video_evidence_path)
        self.assertIn(event_id, event.face_snapshot_path)
        self.assertTrue(Path(event.video_evidence_path).exists())
        self.assertTrue(Path(event.face_snapshot_path).exists())

        # 2. Write to CSV and read back
        self.assertTrue(storage.append_event(event))

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
        self.assertEqual(len(reader), 1)
        row = reader[0]

        # 3. Verify identical event_id in CSV row and referenced paths
        self.assertEqual(row["event_id"], event_id)
        self.assertEqual(row["video_evidence_path"], event.video_evidence_path)
        self.assertEqual(row["face_snapshot_path"], event.face_snapshot_path)
        self.assertEqual(row["recognized_person"], "Alice")
        self.assertEqual(row["attribution_status"], "ATTRIBUTED")

    def test_bystander_isolation_with_person_history(self):
        """Verify face recognition only inspects crops from the offender's bounding box history."""
        # Initialize adapter with dummy registry
        with open(self.faces_path, "w", encoding="utf-8") as f:
            json.dump({"Alice": {"embedding": [1.0] + [0.0] * 511}}, f)

        adapter = FaceRecognitionAdapter(
            faces_json_path=self.faces_path,
            similarity_threshold=0.5,
            min_sharpness=0.0,
        )
        adapter._load_registry()
        adapter._is_initialized = True

        mock_app = MagicMock()
        adapter._app = mock_app

        # Frame is 600x800 with distinct regions
        frame = np.full((600, 800, 3), 128, dtype=np.uint8)
        frames = [(100.0, frame, 1), (100.5, frame, 2)]

        # Track history only contains the offender's bounding box: [10, 10, 80, 80]
        person_history = [
            (1, 100.0, BoundingBox(10, 10, 80, 80)),
            (2, 100.5, BoundingBox(12, 10, 82, 80)),
        ]

        # Mock app.get() returns a detected face
        mock_face = MagicMock()
        mock_face.embedding = np.array([1.0] + [0.0] * 511, dtype=np.float32)
        mock_face.det_score = 0.95
        mock_face.bbox = np.array([5, 5, 55, 55], dtype=np.float32)
        mock_app.get.return_value = [mock_face]

        event = ConfirmedLitterEvent(
            event_id="evt_test_bystander",
            event_type=DisposalEventType.OPEN_GROUND_LITTERING,
            estimated_release_time="2026-11-19T10:00:00.000Z",
            estimated_release_timestamp=100.0,
            confirmed_at="2026-11-19T10:00:03.000Z",
            confirmed_timestamp=103.0,
            waste_category="residual",
            waste_confidence=0.88,
            waste_track_id="Waste_1",
            person_track_id="Person_1",
            attribution_status=AttributionStatus.ATTRIBUTED,
        )

        name, conf, r_stat, crop = adapter.process_event(
            event=event,
            frames=frames,
            person_box=(10, 10, 80, 80),
            person_history=person_history,
        )

        self.assertEqual(r_stat, RecognitionStatus.IDENTIFIED)
        self.assertEqual(name, "Alice")
        self.assertIsNotNone(crop)

        # Crucial check: verify that app.get was called on cropped regions, NOT on the full 600x800 frame
        for call_args in mock_app.get.call_args_list:
            arg_img = call_args[0][0]
            # Height and width must be constrained to the cropped bounding box (approx 70x70 with margin)
            self.assertLess(arg_img.shape[0], 200)
            self.assertLess(arg_img.shape[1], 200)

    def test_faces_json_truncation_auto_recovery(self):
        """Verify FaceRecognitionAdapter auto-heals when faces.json is truncated to 0 bytes."""
        # Truncate faces.json to 0 bytes
        with open(self.faces_path, "w", encoding="utf-8") as f:
            f.write("")
        self.assertEqual(os.path.getsize(self.faces_path), 0)

        # Initialize adapter pointing to the empty faces.json, with reference file in same dir
        adapter = FaceRecognitionAdapter(
            faces_json_path=self.faces_path,
        )
        adapter._load_registry()

        # The adapter should have restored registry from faces_reference.json
        self.assertIn("Alice", adapter._registry)
        self.assertIn("Bob", adapter._registry)
        # The corrupted file should now be restored with valid JSON
        self.assertGreater(os.path.getsize(self.faces_path), 0)

    def test_temporal_window_bounds(self):
        """Verify that rolling frame buffer returns strictly [event_time - 5s, event_time + 5s]."""
        buffer = RollingFrameBuffer(max_seconds=12.0)
        start_t = 1000.0
        # Add 60 frames spaced at 0.2s (total 12 seconds: 1000.0 to 1011.8)
        for i in range(60):
            t = start_t + i * 0.2
            buffer.append(timestamp=t, frame=np.zeros((10, 10, 3), dtype=np.uint8), frame_idx=i)

        event_time = 1006.0
        window_frames = buffer.get_window(
            start_ts=event_time - 5.0,
            end_ts=event_time + 5.0,
        )

        # Window: 1001.0 to 1011.0. With 0.2s step, that's 51 frames (1001.0 to 1011.0 inclusive)
        self.assertGreater(len(window_frames), 45)
        self.assertLessEqual(len(window_frames), 55)
        # Check first and last frame timestamp
        self.assertGreaterEqual(window_frames[0][0], 1001.0)
        self.assertLessEqual(window_frames[-1][0], 1011.0)

    def test_concurrent_disposal_event_isolation(self):
        """Verify distinct sequential events maintain separate IDs and do not collide in storage."""
        storage = CSVEventStorage(csv_path=self.csv_path)

        event1 = ConfirmedLitterEvent(
            event_id="evt_001",
            event_type=DisposalEventType.OPEN_GROUND_LITTERING,
            estimated_release_time="2026-11-19T10:00:01.000Z",
            estimated_release_timestamp=1.0,
            confirmed_at="2026-11-19T10:00:04.000Z",
            confirmed_timestamp=4.0,
            waste_category="organic",
            waste_confidence=0.8,
            waste_track_id="Waste_1",
            person_track_id="Person_1",
            recognized_person="PersonA",
            attribution_status=AttributionStatus.ATTRIBUTED,
            recognition_status=RecognitionStatus.IDENTIFIED,
            video_evidence_path="vid_001.mp4",
            face_snapshot_path="face_001.jpg",
        )

        event2 = ConfirmedLitterEvent(
            event_id="evt_002",
            event_type=DisposalEventType.BIN_DISPOSAL,
            estimated_release_time="2026-11-19T10:00:03.000Z",
            estimated_release_timestamp=3.0,
            confirmed_at="2026-11-19T10:00:06.000Z",
            confirmed_timestamp=6.0,
            waste_category="recyclable",
            waste_confidence=0.9,
            waste_track_id="Waste_2",
            person_track_id="Person_2",
            recognized_person="Unknown",
            attribution_status=AttributionStatus.ATTRIBUTED,
            recognition_status=RecognitionStatus.UNKNOWN,
            video_evidence_path="vid_002.mp4",
            face_snapshot_path="face_002.jpg",
        )

        self.assertTrue(storage.append_event(event1))
        self.assertTrue(storage.append_event(event2))

        with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["event_id"], "evt_001")
        self.assertEqual(rows[0]["event_type"], "OPEN_GROUND_LITTERING")
        self.assertEqual(rows[0]["recognized_person"], "PersonA")
        self.assertEqual(rows[1]["event_id"], "evt_002")
        self.assertEqual(rows[1]["event_type"], "BIN_DISPOSAL")
        self.assertEqual(rows[1]["recognized_person"], "Unknown")


class TestFaceRecognitionConfigurationAndPolicy(unittest.TestCase):
    """Regression tests verifying baseline recognition thresholds and matching policies."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.faces_path = Path(self.temp_dir.name) / "faces.json"
        registry = {
            "Alice": {"embedding": [1.0] + [0.0] * 511},
            "Bob": {"embedding": [0.0, 1.0] + [0.0] * 510},
        }
        with open(self.faces_path, "w", encoding="utf-8") as f:
            json.dump(registry, f)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_baseline_configuration_constants(self):
        """Verify constructor defaults and settings.yaml match the authorized baseline."""
        import yaml
        settings_path = PROJECT_ROOT / "config" / "settings.yaml"
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        rec_cfg = cfg["recognition"]

        # 1. Verify config/settings.yaml baseline values
        self.assertEqual(rec_cfg["min_det_score"], 0.35)
        self.assertEqual(rec_cfg["min_face_size_px"], 30)
        self.assertEqual(rec_cfg["similarity_threshold"], 0.50)
        self.assertEqual(rec_cfg["ambiguity_margin"], 0.03)
        self.assertEqual(rec_cfg["min_sharpness"], 12.0)

        # 2. Verify FaceRecognitionAdapter constructor defaults
        adapter = FaceRecognitionAdapter(faces_json_path=self.faces_path)
        self.assertEqual(adapter.min_det_score, 0.35)
        self.assertEqual(adapter.min_face_size, 30)
        self.assertEqual(adapter.sim_threshold, 0.50)
        self.assertEqual(adapter.ambiguity_margin, 0.03)
        self.assertEqual(adapter.min_sharpness, 12.0)

    def _create_mock_adapter(self, sim_thresh=0.50, ambiguity_margin=0.03, min_det=0.35, min_size=30, min_sharp=12.0):
        adapter = FaceRecognitionAdapter(
            faces_json_path=self.faces_path,
            similarity_threshold=sim_thresh,
            ambiguity_margin=ambiguity_margin,
            min_det_score=min_det,
            min_face_size_px=min_size,
            min_sharpness=min_sharp,
        )
        adapter._load_registry()
        adapter._is_initialized = True
        adapter._app = MagicMock()
        return adapter

    def _create_event(self):
        return ConfirmedLitterEvent(
            event_id="evt_test_recog_policy",
            event_type=DisposalEventType.OPEN_GROUND_LITTERING,
            estimated_release_time="2026-11-19T10:00:00.000Z",
            estimated_release_timestamp=100.0,
            confirmed_at="2026-11-19T10:00:03.000Z",
            confirmed_timestamp=103.0,
            waste_category="residual",
            waste_confidence=0.88,
            waste_track_id="Waste_1",
            person_track_id="Person_1",
            attribution_status=AttributionStatus.ATTRIBUTED,
        )

    def test_valid_enrolled_face(self):
        """Enrolled identity with similarity >= 0.50 is correctly identified."""
        adapter = self._create_mock_adapter()
        event = self._create_event()

        # Mock face matching Alice (sim = 0.95 >= 0.50)
        mock_face = MagicMock()
        mock_face.embedding = np.array([0.95, 0.05] + [0.0] * 510, dtype=np.float32)
        mock_face.det_score = 0.85
        mock_face.bbox = np.array([10, 10, 60, 60], dtype=np.float32)
        adapter._app.get.return_value = [mock_face]

        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        frames = [(100.0, frame, 1)]
        person_box = (5, 5, 100, 100)

        name, sim, status, crop = adapter.process_event(event, frames, person_box=person_box)
        self.assertEqual(status, RecognitionStatus.IDENTIFIED)
        self.assertEqual(name, "Alice")
        self.assertGreaterEqual(sim, 0.50)

    def test_unknown_face_below_threshold(self):
        """Unenrolled face with similarity < 0.50 is marked UNKNOWN."""
        adapter = self._create_mock_adapter()
        event = self._create_event()

        # Face orthogonal to both Alice and Bob (sim ~ 0.0 < 0.50)
        mock_face = MagicMock()
        mock_face.embedding = np.array([0.0, 0.0, 1.0] + [0.0] * 509, dtype=np.float32)
        mock_face.det_score = 0.80
        mock_face.bbox = np.array([10, 10, 60, 60], dtype=np.float32)
        adapter._app.get.return_value = [mock_face]

        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        frames = [(100.0, frame, 1)]
        person_box = (5, 5, 100, 100)

        name, sim, status, crop = adapter.process_event(event, frames, person_box=person_box)
        self.assertEqual(status, RecognitionStatus.UNKNOWN)
        self.assertEqual(name, "Unknown")
        self.assertLess(sim, 0.50)

    def test_low_quality_face_rejection(self):
        """Faces failing detection score (<0.35), size (<30px), or sharpness (<12.0) are rejected."""
        adapter = self._create_mock_adapter()
        event = self._create_event()
        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        frames = [(100.0, frame, 1)]
        person_box = (5, 5, 100, 100)

        # 1. Detection score < 0.35
        mock_face_low_det = MagicMock()
        mock_face_low_det.det_score = 0.20
        mock_face_low_det.bbox = np.array([10, 10, 60, 60], dtype=np.float32)
        adapter._app.get.return_value = [mock_face_low_det]
        _, _, status, _ = adapter.process_event(event, frames, person_box=person_box)
        self.assertEqual(status, RecognitionStatus.NO_FACE)

        # 2. Face size < 30px (e.g. 20x20)
        mock_face_small = MagicMock()
        mock_face_small.det_score = 0.90
        mock_face_small.bbox = np.array([10, 10, 25, 25], dtype=np.float32)  # width 15, height 15
        adapter._app.get.return_value = [mock_face_small]
        _, _, status, _ = adapter.process_event(event, frames, person_box=person_box)
        self.assertEqual(status, RecognitionStatus.NO_FACE)

        # 3. Low sharpness (completely uniform blank crop has Laplacian var = 0 < 12.0)
        mock_face_blur = MagicMock()
        mock_face_blur.det_score = 0.90
        mock_face_blur.bbox = np.array([10, 10, 60, 60], dtype=np.float32)
        adapter._app.get.return_value = [mock_face_blur]
        blank_frame = np.full((200, 200, 3), 128, dtype=np.uint8)
        _, _, status, _ = adapter.process_event(event, [(100.0, blank_frame, 1)], person_box=person_box)
        self.assertEqual(status, RecognitionStatus.NO_FACE)

    def test_ambiguous_matches_yield_unknown(self):
        """Top match within ambiguity margin (0.03) of second match is marked UNKNOWN."""
        adapter = self._create_mock_adapter()
        event = self._create_event()

        # Embedding has nearly equal similarity to Alice and Bob (diff < 0.03)
        # Alice is [1, 0, ...], Bob is [0, 1, ...]
        # Vector [0.707, 0.707, ...] has equal similarity 0.707 to both
        mock_face = MagicMock()
        mock_face.embedding = np.array([0.71, 0.70] + [0.0] * 510, dtype=np.float32)
        mock_face.det_score = 0.90
        mock_face.bbox = np.array([10, 10, 60, 60], dtype=np.float32)
        adapter._app.get.return_value = [mock_face]

        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        frames = [(100.0, frame, 1)]
        person_box = (5, 5, 100, 100)

        name, sim, status, crop = adapter.process_event(event, frames, person_box=person_box)
        self.assertEqual(status, RecognitionStatus.UNKNOWN)
        self.assertEqual(name, "Unknown")


class TestEvidenceRecorderAndCameraTimestamps(unittest.TestCase):
    """Regression tests for face snapshot fallback and video-file timestamp alignment."""

    def test_face_snapshot_saved_when_frame_buffer_empty(self):
        """Face snapshot must still be saved even if rolling buffer has no video frames."""
        with tempfile.TemporaryDirectory() as tmpd:
            evidence_dir = Path(tmpd) / "evidence"
            empty_buffer = RollingFrameBuffer(max_seconds=12.0)
            recorder = EvidenceRecorder(
                evidence_dir=evidence_dir,
                frame_buffer=empty_buffer,
                pre_event_seconds=5.0,
                post_event_seconds=5.0,
            )
            event = ConfirmedLitterEvent(
                event_id="evt_empty_buf_face_0001",
                event_type=DisposalEventType.OPEN_GROUND_LITTERING,
                estimated_release_time="2026-11-26T12:00:00Z",
                estimated_release_timestamp=100.0,
                confirmed_at="2026-11-26T12:00:03Z",
                confirmed_timestamp=103.0,
                waste_category="residual",
                waste_confidence=0.75,
                waste_track_id="Waste_1",
                person_track_id="Person_1",
                attribution_status=AttributionStatus.ATTRIBUTED,
                recognition_status=RecognitionStatus.UNKNOWN,
            )
            face_crop = np.full((64, 64, 3), 180, dtype=np.uint8)
            recorder.schedule_clip(event=event, face_crop=face_crop)
            flushed = recorder.flush_all()
            self.assertEqual(len(flushed), 1)
            self.assertEqual(event.video_evidence_path, "")
            self.assertTrue(event.face_snapshot_path)
            self.assertTrue(Path(event.face_snapshot_path).exists())

    def test_video_file_uses_presentation_timestamps(self):
        """SharedCameraService must advance timestamps by 1/fps for pre-recorded video files."""
        import cv2
        from app.capture.camera_service import SharedCameraService

        with tempfile.TemporaryDirectory() as tmpd:
            vid_path = Path(tmpd) / "test_30fps.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (64, 64))
            for _ in range(15):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()

            cam = SharedCameraService(source=str(vid_path), fps=30.0, buffer_duration_seconds=12.0)
            self.assertTrue(cam.open())
            timestamps = []
            for _, ts, _ in cam.stream():
                timestamps.append(ts)
            cam.close()

            self.assertEqual(len(timestamps), 15)
            total_span = timestamps[-1] - timestamps[0]
            # 14 frame intervals at 30 FPS = 14/30 = 0.4667s regardless of CPU speed
            self.assertAlmostEqual(total_span, 14.0 / 30.0, places=2)


class TestFalsePositiveBinAndJitterResilience(unittest.TestCase):
    """Regression tests for low-confidence human-body bin guard and 30-FPS stationary jitter."""

    def _make_engine(self):
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager

        zm = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        return PersonWasteAssociationEngine(
            zone_manager=zm,
            holding_max_distance_px=160.0,
            holding_iou_threshold=0.05,
            min_holding_frames=2,
            separation_distance_delta_px=20.0,
            stationary_duration_seconds=3.0,
            event_cooldown_seconds=4.0,
            ambiguity_margin_px=35.0,
        )

    def test_low_conf_human_sleeve_in_bin_zone_does_not_emit_bin_disposal(self):
        """Low-confidence (<0.30) Stage-2 track inside person's upper/mid body must not trigger BIN_DISPOSAL."""
        from app.common_types import TrackedObject

        engine = self._make_engine()
        # Person standing near bin_primary [0.70..0.95, 0.55..0.95] in 480x864 frame
        person = TrackedObject(
            track_id="Person_1",
            raw_id=1,
            class_name="person",
            confidence=0.90,
            bbox=BoundingBox(220, 220, 370, 780),
            last_frame_idx=1,
            last_timestamp=100.0,
        )
        # Frame 215 (0.1555) and Frame 283 spike (0.2633) both < 0.30 while inside person body (ioa=1.0)
        for idx, conf in enumerate([0.1555, 0.2633], start=1):
            sleeve_fp = TrackedObject(
                track_id="Waste_10",
                raw_id=10,
                class_name="residual",
                confidence=conf,
                bbox=BoundingBox(340, 500, 365, 560),
                last_frame_idx=idx,
                last_timestamp=100.0 + idx * 0.1,
            )
            evs = engine.process_frame([person], [sleeve_fp], 480, 864, idx, 100.0 + idx * 0.1)
            self.assertEqual(len(evs), 0, f"Low-confidence ({conf}) detection inside person body must not emit BIN_DISPOSAL")

        # Persistent forearm track: >=10 deferred frames (<0.30) inside person body followed by 0.3614 spike
        # while STILL inside person body must NOT emit a delayed BIN_DISPOSAL.
        for k in range(12):
            conf_k = 0.15 if k < 11 else 0.3614
            fp_k = TrackedObject("Waste_10", 10, "residual", conf_k, BoundingBox(340, 500, 365, 560), 10 + k, 101.0 + k * 0.033)
            evs = engine.process_frame([person], [fp_k], 480, 864, 10 + k, 101.0 + k * 0.033)
            self.assertEqual(len(evs), 0, "Persistent unseparated body-part track must not emit delayed BIN_DISPOSAL on spike")

        # Genuine item separated from person body inside bin_primary MUST still emit BIN_DISPOSAL even if low-conf
        gen_sep = TrackedObject("Waste_GenSep", 11, "recyclable", 0.28, BoundingBox(380, 520, 410, 570), 30, 102.0)
        evs_sep = engine.process_frame([person], [gen_sep], 480, 864, 30, 102.0)
        self.assertEqual(len(evs_sep), 1, "Separated waste inside bin_primary must confirm BIN_DISPOSAL")
        self.assertEqual(evs_sep[0].event_type, DisposalEventType.BIN_DISPOSAL)

    def test_zone_geometry_and_calibration_validation(self):
        """Verify ZoneManager rejects invalid polygons and flags uncalibrated bin zones as NEEDS_HUMAN."""
        import yaml
        from app.association.zones import ZoneManager

        # 1. Production config/zones.yaml has valid geometry but uncalibrated bin_primary
        prod_zm = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        self.assertTrue(prod_zm.has_uncalibrated_bins())
        ok, issues = prod_zm.validate_zones()
        self.assertFalse(ok)
        self.assertTrue(any("NEEDS_HUMAN" in i for i in issues))

        # 2. Invalid polygon (out-of-bounds normalized coords & <3 vertices) is rejected safely
        with tempfile.TemporaryDirectory() as tmpd:
            z_path = Path(tmpd) / "bad_zones.yaml"
            z_cfg = {
                "zones": {
                    "bad_bin": {"zone_id": "bad_bin", "zone_type": "bin", "is_normalized": True, "polygon": [[1.5, 0.5], [0.9, 0.5], [0.9, 0.9]]},
                    "cal_bin": {"zone_id": "cal_bin", "zone_type": "bin", "is_normalized": True, "calibrated": True, "polygon": [[0.7, 0.55], [0.95, 0.55], [0.95, 0.95], [0.7, 0.95]]},
                    "ground": {"zone_id": "ground", "zone_type": "ground", "is_normalized": True, "polygon": [[0.0, 0.25], [1.0, 0.25], [1.0, 1.0], [0.0, 1.0]]},
                }
            }
            z_path.write_text(yaml.safe_dump(z_cfg), encoding="utf-8")
            zm = ZoneManager(z_path)
            self.assertNotIn("bad_bin", zm.zones)
            self.assertIn("cal_bin", zm.zones)
            self.assertFalse(zm.has_uncalibrated_bins())
            ok2, issues2 = zm.validate_zones()
            self.assertTrue(ok2, f"Expected valid calibrated zones, got {issues2}")

    def test_stationary_jitter_matrix_carried_settling_and_track_id_change(self):
        """Verify carried/settling/track-id-change stationary matrix without weakening 3.0s dwell."""
        from app.common_types import TrackedObject

        engine = self._make_engine()
        person = TrackedObject("Person_1", 1, "person", 0.90, BoundingBox(150, 200, 300, 750), 1, 100.0)

        # C. Carried/held inside person volume -> stationary confirmation must NOT advance
        for i in range(100):
            t_i = 100.0 + i * (1.0 / 30.0)
            held = TrackedObject("Waste_Held", 1, "recyclable", 0.70, BoundingBox(200, 400, 230, 440), i + 1, t_i)
            evs = engine.process_frame([person], [held], 480, 864, i + 1, t_i)
            self.assertEqual(len(evs), 0, "Carried item inside person volume must never confirm")

        # E. Impact & settling motion (first 1.0s moving 4px/frame, then stationary 3.1s with 1.5px jitter)
        engine_settle = self._make_engine()
        for i in range(3):
            t_i = 200.0 + i * (1.0 / 30.0)
            b = TrackedObject("Waste_Settle", 2, "recyclable", 0.70, BoundingBox(200, 400, 230, 440), i + 1, t_i)
            engine_settle.process_frame([person], [b], 480, 864, i + 1, t_i)

        # Settling phase: 30 frames (1.0s) moving 4px/frame vertically
        for k in range(30):
            t_k = 200.1 + k * (1.0 / 30.0)
            b = TrackedObject("Waste_Settle", 2, "recyclable", 0.60, BoundingBox(100, 500 + k * 4.0, 125, 530 + k * 4.0), 10 + k, t_k)
            evs = engine_settle.process_frame([person], [b], 480, 864, 10 + k, t_k)
            self.assertEqual(len(evs), 0, "Must not confirm during impact/settling motion")

        # Stationary phase after settling: must take full 3.0s from end of settling
        confirmed = []
        for k in range(95):
            t_k = 201.1 + k * (1.0 / 30.0)
            jit = 1.5 if (k % 12 == 0) else 0.0
            b = TrackedObject("Waste_Settle", 2, "recyclable", 0.60, BoundingBox(100 + jit, 620, 125 + jit, 650), 40 + k, t_k)
            evs = engine_settle.process_frame([person], [b], 480, 864, 40 + k, t_k)
            confirmed.extend(evs)
        self.assertEqual(len(confirmed), 1, "Must confirm only after full 3.0s stationary post-settling")
        self.assertGreaterEqual(confirmed[0].confirmed_timestamp - 201.1, 3.0 - 1e-6)

        # D. Track ID change on already-confirmed stationary deposit -> suppressed as duplicate, not merged with unrelated
        dup_ev = []
        for k in range(95):
            t_k = 205.0 + k * (1.0 / 30.0)
            b_reacq = TrackedObject("Waste_Reacq", 3, "recyclable", 0.60, BoundingBox(100, 620, 125, 650), 140 + k, t_k)
            dup_ev.extend(engine_settle.process_frame([person], [b_reacq], 480, 864, 140 + k, t_k))
        self.assertEqual(len(dup_ev), 0, "Reacquired track at same stationary deposit must be suppressed as duplicate")

    def test_30fps_quantization_jitter_does_not_reset_stationary_while_real_motion_does(self):
        """1px single-frame jitter at 30 FPS preserves stationary timer; >=3px/frame motion resets it."""
        from app.common_types import TrackedObject

        engine = self._make_engine()
        person = TrackedObject(
            track_id="Person_1",
            raw_id=1,
            class_name="person",
            confidence=0.90,
            bbox=BoundingBox(200, 200, 350, 750),
            last_frame_idx=1,
            last_timestamp=100.0,
        )
        # 1. Hold bottle for 3 frames
        for i in range(3):
            bottle = TrackedObject(
                track_id="Waste_14",
                raw_id=14,
                class_name="recyclable",
                confidence=0.65,
                bbox=BoundingBox(240, 400, 270, 440),
                last_frame_idx=i + 1,
                last_timestamp=100.0 + i * (1.0 / 30.0),
            )
            engine.process_frame([person], [bottle], 480, 864, i + 1, 100.0 + i * (1.0 / 30.0))

        # 2. Separate and land on open ground at (180, 740) with +-1.2px jitter every 10 frames (36 px/s at 30 FPS)
        confirmed_events = []
        for k in range(95):  # ~3.17 seconds at 30 FPS
            jitter = 1.2 if (k % 10 == 5) else 0.0
            t_k = 100.2 + k * (1.0 / 30.0)
            bottle = TrackedObject(
                track_id="Waste_14",
                raw_id=14,
                class_name="recyclable",
                confidence=0.55,
                bbox=BoundingBox(170 + jitter, 730, 190 + jitter, 755),
                last_frame_idx=10 + k,
                last_timestamp=t_k,
            )
            evs = engine.process_frame([person], [bottle], 480, 864, 10 + k, t_k)
            confirmed_events.extend(evs)

        self.assertEqual(len(confirmed_events), 1, "1.2px 30-FPS jitter must not prevent 3.0s open-ground confirmation")
        self.assertEqual(confirmed_events[0].event_type, DisposalEventType.OPEN_GROUND_LITTERING)

        # 3. Verify genuine motion (step_disp = 3.5px/frame -> 105 px/s, staying in open_ground_default) resets timer
        engine2 = self._make_engine()
        for i in range(3):
            t_i = 200.0 + i * (1.0 / 30.0)
            b = TrackedObject(track_id="Waste_20", raw_id=20, class_name="recyclable", confidence=0.65, bbox=BoundingBox(240, 400, 270, 440), last_frame_idx=i + 1, last_timestamp=t_i)
            engine2.process_frame([person], [b], 480, 864, i + 1, t_i)
        moving_events = []
        for k in range(95):
            t_k = 200.2 + k * (1.0 / 30.0)
            b = TrackedObject(
                track_id="Waste_20",
                raw_id=20,
                class_name="recyclable",
                confidence=0.55,
                bbox=BoundingBox(100, 350 + k * 3.5, 120, 375 + k * 3.5),
                last_frame_idx=10 + k,
                last_timestamp=t_k,
            )
            moving_events.extend(engine2.process_frame([person], [b], 480, 864, 10 + k, t_k))
        self.assertEqual(len(moving_events), 0, "Continuously rolling/moving waste must NOT confirm")


class TestOpenGroundPrimaryLifecycle(unittest.TestCase):
    """Focused tests for open-ground-only product workflow (emit_bin_disposal=False)."""

    def _make_open_ground_engine(self):
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager

        zm = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        return PersonWasteAssociationEngine(
            zone_manager=zm,
            holding_max_distance_px=160.0,
            holding_iou_threshold=0.05,
            min_holding_frames=2,
            separation_distance_delta_px=20.0,
            stationary_duration_seconds=3.0,
            event_cooldown_seconds=4.0,
            ambiguity_margin_px=35.0,
            emit_bin_disposal=False,
        )

    def test_open_ground_only_never_emits_bin_disposal_and_requires_full_ground_lifecycle(self):
        """With emit_bin_disposal=False, bin-zone entry alone never emits BIN_DISPOSAL;
        full hold -> separation -> 3.0s stationary emits OPEN_GROUND_LITTERING.
        """
        from app.common_types import TrackedObject

        engine = self._make_open_ground_engine()
        person = TrackedObject("Person_1", 1, "person", 0.90, BoundingBox(300, 200, 420, 750), 1, 100.0)

        # 1. Carried inside bin_primary [0.70..0.95, 0.55..0.95] -> must NOT emit BIN_DISPOSAL
        for i in range(5):
            t_i = 100.0 + i * (1.0 / 30.0)
            w_held = TrackedObject("Waste_1", 1, "recyclable", 0.85, BoundingBox(350, 500, 380, 540), i + 1, t_i)
            evs = engine.process_frame([person], [w_held], 480, 864, i + 1, t_i)
            self.assertEqual(len(evs), 0, "emit_bin_disposal=False must not emit BIN_DISPOSAL")

        # 2. Person walks away and waste rests stationary on ground for 3.1s
        person_far = TrackedObject("Person_1", 1, "person", 0.90, BoundingBox(50, 200, 170, 750), 10, 100.3)
        confirmed = []
        for k in range(95):
            t_k = 100.3 + k * (1.0 / 30.0)
            w_ground = TrackedObject("Waste_1", 1, "recyclable", 0.80, BoundingBox(350, 700, 380, 740), 10 + k, t_k)
            confirmed.extend(engine.process_frame([person_far], [w_ground], 480, 864, 10 + k, t_k))

        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].event_type, DisposalEventType.OPEN_GROUND_LITTERING)
        self.assertEqual(confirmed[0].person_track_id, "Person_1")

    def test_pre_existing_litter_walk_past_and_arm_sleeve_emit_zero_events(self):
        """Walk-past existing litter and forearm overlap must emit 0 events."""
        from app.common_types import TrackedObject

        engine = self._make_open_ground_engine()
        for k in range(100):
            t_k = 10.0 + k * (1.0 / 30.0)
            p = TrackedObject("Person_1", 1, "person", 0.90, BoundingBox(50 + k * 2.0, 200, 170 + k * 2.0, 750), k + 1, t_k)
            pre = TrackedObject("Waste_Pre", 1, "residual", 0.70, BoundingBox(150, 700, 180, 740), k + 1, t_k)
            arm = TrackedObject("Waste_Arm", 2, "residual", 0.45, BoundingBox(110 + k * 2.0, 420, 145 + k * 2.0, 500), k + 1, t_k)
            evs = engine.process_frame([p], [pre, arm], 480, 864, k + 1, t_k)
            self.assertEqual(len(evs), 0)

    def test_coordinator_defaults_to_open_ground_only(self):
        """ApplicationCoordinator must default emit_bin_disposal=False."""
        import yaml
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertTrue(coord.initialize(source_override="0"))
            self.assertFalse(coord.association_engine.emit_bin_disposal)
            coord.camera.close() if coord.camera else None

    def test_preflight_rejects_emit_bin_disposal_true_and_missing_model(self):
        """Preflight must reject association.emit_bin_disposal=True and missing model paths."""
        import yaml
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg["association"]["emit_bin_disposal"] = True
            cfg_path = tmp / "bad_bin_cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertFalse(coord.initialize(source_override="0"))

            cfg["association"]["emit_bin_disposal"] = False
            cfg["models"]["waste"]["model_path"] = str(tmp / "nonexistent.pt")
            cfg_path2 = tmp / "bad_model_cfg.yaml"
            cfg_path2.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            coord2 = ApplicationCoordinator(settings_path=cfg_path2, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertFalse(coord2.initialize(source_override="0"))

    def test_end_to_end_open_ground_coordinator_integration_fixture(self):
        """Deterministic positive integration fixture exercising real tracker, association,
        3.0s stationary confirmation, 5s+5s evidence MP4, and CSV persistence through ApplicationCoordinator.
        """
        import cv2
        import yaml
        from app.common_types import Detection
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            vid_path = tmp / "synthetic_open_ground.mp4"
            evi_dir = tmp / "evidence"
            csv_path = tmp / "events.csv"

            # Create 450-frame (15.0s @ 30 FPS) 480x640 video so >= 5.0s exists before and after release
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (640, 480))
            blank = np.full((480, 640, 3), 60, dtype=np.uint8)
            for _ in range(450):
                writer.write(blank)
            writer.release()

            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(evi_dir)
            cfg["storage"]["csv_path"] = str(csv_path)
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertTrue(coord.initialize(source_override=str(vid_path)))

            frame_counter = {"n": 0}

            def mock_person_detect(_frame):
                idx = frame_counter["n"] + 1
                frame_counter["n"] = idx
                # Person walks in (x=100..220), drops at f=220, walks away to x=450..570
                if idx < 230:
                    return [Detection(0, "person", 0.92, BoundingBox(100, 120, 220, 420))]
                return [Detection(0, "person", 0.92, BoundingBox(450, 120, 570, 420))]

            def mock_waste_detect(_frame, person_boxes=None):
                idx = frame_counter["n"]
                # Carried frames 180..220 (>= 6.0s) -> falls 221..230 -> stationary on ground 231..450
                if 180 <= idx <= 220:
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, 240, 180, 280))]
                if 221 <= idx <= 230:
                    y = 280 + (idx - 220) * 10.0
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, y, 180, y + 40))]
                if idx > 230:
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, 380, 180, 420))]
                return []

            coord.person_detector.detect = mock_person_detect
            coord.waste_detector.detect = mock_waste_detect
            coord.run()

            self.assertEqual(coord.frame_count, 450)
            self.assertEqual(coord.total_events, 1)
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["event_type"], "OPEN_GROUND_LITTERING")

            clip_path = Path(rows[0]["video_evidence_path"])
            self.assertTrue(clip_path.is_file(), f"Missing evidence clip: {clip_path}")
            cap = cv2.VideoCapture(str(clip_path))
            self.assertTrue(cap.isOpened())
            decoded_frames = 0
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                if decoded_frames == 0:
                    self.assertEqual(frm.shape, (480, 640, 3))
                decoded_frames += 1
            cap.release()
            self.assertGreaterEqual(decoded_frames, 295, f"Expected ~10s (~300 frames), got {decoded_frames}")
            self.assertEqual(rows[0]["person_track_id"], "Person_1")
            self.assertEqual(rows[0]["attribution_status"], "ATTRIBUTED")
            self.assertTrue(Path(rows[0]["video_evidence_path"]).exists())

    def test_waste_tracker_reconnects_across_drop_gap_and_class_flip(self):
        """Dropped waste reappearing after >20 frames and class flip must keep its carried track ID."""
        from app.common_types import BoundingBox, Detection
        from app.tracking.tracker import SingleCategoryTracker

        tracker = SingleCategoryTracker(
            namespace_prefix="Waste",
            high_thresh=0.30,
            low_thresh=0.10,
            match_thresh=0.70,
            max_lost_frames=30,
            enable_trajectory_reconnection=True,
        )
        # Frame 1: carried bottle detected as residual
        t1 = tracker.update([Detection(2, "residual", 0.75, BoundingBox(260, 480, 340, 580))], 1, 100.0)
        self.assertEqual(len(t1), 1)
        orig_id = t1[0].track_id

        # Frames 2..30 (~0.97s): bottle blurred/undetected during drop
        for f in range(2, 31):
            tracker.update([], f, 100.0 + (f - 1) / 30.0)

        # Frame 31 (~1.0s later): bottle lands ~170px lower and classifies as recyclable
        t31 = tracker.update([Detection(1, "recyclable", 0.55, BoundingBox(295, 670, 330, 725))], 31, 101.0)
        self.assertEqual(len(t31), 1)
        self.assertEqual(t31[0].track_id, orig_id)

    def test_low_fps_single_held_frame_and_jitter_confirm_open_ground_littering(self):
        """At ~1.8 FPS (1 held frame) with slight camera jitter (<45px), open-ground throw confirms."""
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager
        from app.common_types import AttributionStatus, BoundingBox, DisposalEventType, TrackedObject

        zones = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        engine = PersonWasteAssociationEngine(
            zone_manager=zones,
            min_holding_frames=2,
            stationary_duration_seconds=3.0,
            emit_bin_disposal=False,
        )
        p = TrackedObject("Person_1", 1, "person", 0.92, BoundingBox(150, 200, 320, 620), 1, 100.0)
        # 1) Single held frame at t=100.0s (1.8 FPS sampling)
        w_held = TrackedObject("Waste_1", 1, "recyclable", 0.80, BoundingBox(260, 360, 310, 420), 1, 100.0)
        evs = engine.process_frame([p], [w_held], 640, 640, 1, 100.0)
        self.assertEqual(len(evs), 0)

        # 2) Ground contact + separation + slight bbox jitter (<45px) over >3.0s
        p_away = TrackedObject("Person_1", 1, "person", 0.92, BoundingBox(450, 200, 600, 620), 17, 100.55)
        confirmed = []
        for idx, (t, dx, dy) in enumerate([
            (100.55, 0, 0),
            (101.10, 5, -4),
            (101.65, -4, 6),
            (102.20, 8, -3),
            (102.75, 10, 2),
            (103.30, 12, -5),
            (103.85, 9, 4),
        ], start=2):
            w_gnd = TrackedObject("Waste_1", 1, "recyclable", 0.65, BoundingBox(270 + dx, 560 + dy, 305 + dx, 615 + dy), idx * 16, t)
            confirmed.extend(engine.process_frame([p_away], [w_gnd], 640, 640, idx * 16, t))

        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].event_type, DisposalEventType.OPEN_GROUND_LITTERING)
        self.assertEqual(confirmed[0].person_track_id, "Person_1")
        self.assertEqual(confirmed[0].attribution_status, AttributionStatus.ATTRIBUTED)

    def test_handling_folding_raising_and_transferring_object_never_emits_event(self):
        """Holding, folding, raising toward chest, or transferring between hands must emit 0 events."""
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager
        from app.common_types import BoundingBox, TrackedObject

        zones = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        engine = PersonWasteAssociationEngine(
            zone_manager=zones,
            min_holding_frames=2,
            stationary_duration_seconds=3.0,
            emit_bin_disposal=False,
        )
        p = TrackedObject("Person_1", 1, "person", 0.94, BoundingBox(50, 10, 620, 475), 1, 100.0)
        events = []
        # 5.0 seconds of manipulating/transferring tissue inside upper/mid body
        for i in range(12):
            t = 100.0 + i * 0.45
            x_shift = (i % 3) * 25
            w = TrackedObject("Waste_1", 1, "recyclable", 0.70, BoundingBox(150 + x_shift, 140, 230 + x_shift, 220), i + 1, t)
            events.extend(engine.process_frame([p], [w], 640, 480, i + 1, t))

        self.assertEqual(len(events), 0)
        traj = engine._track_states.get("Waste_1")
        self.assertIsNotNone(traj)
        self.assertFalse(traj.release_confirmed)
        self.assertEqual(traj.last_rejection_reason, "NO_CONFIRMED_RELEASE")

    def test_expired_waste_track_after_2_5s_gap_does_not_inherit_stale_state(self):
        """At low FPS, a >2.5s unseen gap must expire the old track instead of inheriting stale state."""
        from app.common_types import BoundingBox, Detection
        from app.tracking.tracker import SingleCategoryTracker

        tracker = SingleCategoryTracker(
            namespace_prefix="Waste",
            high_thresh=0.30,
            low_thresh=0.10,
            match_thresh=0.70,
            max_lost_frames=30,
            enable_trajectory_reconnection=True,
        )
        t1 = tracker.update([Detection(1, "recyclable", 0.80, BoundingBox(20, 100, 140, 260))], 1, 100.0)
        self.assertEqual(t1[0].track_id, "Waste_1")

        # 6 sparse frames (~3.3s unseen gap, well under 30 frames)
        for k in range(1, 7):
            tracker.update([], k + 1, 100.0 + k * 0.55)

        t_new = tracker.update([Detection(1, "recyclable", 0.75, BoundingBox(30, 380, 150, 475))], 8, 103.85)
        self.assertEqual(len(t_new), 1)
        self.assertNotEqual(t_new[0].track_id, "Waste_1")

    def test_waste_tracker_initializes_track_at_configured_025_confidence(self):
        """Waste detections in [0.25, 0.30) must initialize tracks when waste_high_thresh=0.25."""
        from app.common_types import BoundingBox, Detection
        from app.tracking.tracker import MultiObjectTrackingService

        tracker = MultiObjectTrackingService(
            high_thresh=0.30,
            low_thresh=0.10,
            match_thresh=0.70,
            track_buffer=30,
            waste_high_thresh=0.25,
        )
        _, tracked_waste = tracker.update(
            [],
            [Detection(1, "recyclable", 0.26, BoundingBox(200, 300, 250, 360))],
            1,
            100.0,
        )
        self.assertEqual(len(tracked_waste), 1)
        self.assertEqual(tracked_waste[0].track_id, "Waste_1")

    def test_waste_detector_inference_error_sets_explicit_last_error(self):
        """Inference exceptions must record last_error and increment inference_error_count."""
        import numpy as np
        from unittest.mock import MagicMock
        from app.detection.waste_detector import WasteDetector

        wd = WasteDetector.__new__(WasteDetector)
        wd.model = MagicMock()
        wd.model.predict.side_effect = RuntimeError("cpu inference failure")
        wd.confidence_threshold = 0.25
        wd.image_size = 416
        wd.device = "cpu"
        wd._torch = __import__("torch")
        wd.last_error = None
        wd.inference_error_count = 0

        res = wd.detect(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(res, [])
        self.assertEqual(wd.inference_error_count, 1)
        self.assertIn("cpu inference failure", wd.last_error)

    def test_unheld_first_frame_object_never_arms_release_confirmed_or_ground_contact(self):
        """An unheld object on frame 1 must not arm release_confirmed or ground_contact_timestamp."""
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager
        from app.common_types import BoundingBox, TrackedObject

        zones = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        engine = PersonWasteAssociationEngine(zone_manager=zones, emit_bin_disposal=False)
        w = TrackedObject("Waste_1", 1, "recyclable", 0.70, BoundingBox(300, 380, 340, 420), 1, 100.0)
        events = engine.process_frame([], [w], 640, 480, 1, 100.0)
        self.assertEqual(events, [])
        traj = engine._track_states["Waste_1"]
        self.assertFalse(traj.release_confirmed)
        self.assertIsNone(traj.ground_contact_timestamp)
        self.assertEqual(traj.last_rejection_reason, "PERSON_ASSOCIATION_UNVERIFIED")

    def test_shared_camera_service_masks_rtsp_credentials(self):
        """RTSP/HTTP passwords must be masked in SharedCameraService.mask_source and logs."""
        from app.capture.camera_service import SharedCameraService

        raw = "rtsp://admin:SuperSecret123@192.168.1.55:554/stream1"
        masked = SharedCameraService.mask_source(raw)
        self.assertNotIn("SuperSecret123", masked)
        self.assertIn("admin:***@192.168.1.55:554/stream1", masked)

    def test_shared_camera_service_invalid_file_fps_falls_back_cleanly(self):
        """Corrupt or NaN CAP_PROP_FPS on video files must fall back to target_fps."""
        import cv2
        from unittest.mock import MagicMock, patch
        from app.capture.camera_service import SharedCameraService

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.return_value = float("nan")
        with patch("os.path.isfile", return_value=True), patch("cv2.VideoCapture", return_value=fake_cap):
            svc = SharedCameraService("fake.mp4", fps=25.0)
            self.assertTrue(svc.open())
            self.assertEqual(svc.fps, 25.0)

    def test_shared_camera_service_reconnects_live_stream_and_keeps_monotonic_timestamps(self):
        """Live _attempt_reconnect must reopen capture without resetting monotonic timestamps."""
        import numpy as np
        from unittest.mock import MagicMock
        from app.capture.camera_service import SharedCameraService

        svc = SharedCameraService("rtsp://admin:pass@10.0.0.5:554/live")
        svc._is_video_file = False
        svc._is_opened = True
        svc._stream_start_ts = 100.0
        svc._last_frame_ts = 105.0

        new_cap = MagicMock()
        new_cap.isOpened.return_value = True
        new_cap.read.return_value = (True, np.zeros((64, 64, 3), dtype=np.uint8))
        svc._create_capture = MagicMock(return_value=new_cap)

        self.assertTrue(svc._attempt_reconnect())
        self.assertEqual(svc.reconnect_count, 1)
        ok, frame, ts, idx = svc.read_frame()
        self.assertTrue(ok)
        self.assertGreater(ts, 105.0)

    def test_cross_source_container_formats_decode_via_shared_camera_service(self):
        """MP4, AVI, MOV, and MKV must decode identically through SharedCameraService."""
        import cv2, tempfile
        from pathlib import Path
        from app.capture.camera_service import SharedCameraService

        src = PROJECT_ROOT / "validation" / "incoming_whatsapp" / "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"
        if not src.is_file():
            self.skipTest("Positive WhatsApp clip not present")
        cap = cv2.VideoCapture(str(src))
        frames = [cap.read()[1] for _ in range(5)]
        cap.release()
        frames = [f for f in frames if f is not None]
        h, w = frames[0].shape[:2]

        with tempfile.TemporaryDirectory() as td:
            for ext, fourcc in [(".mp4", "mp4v"), (".avi", "MJPG"), (".mov", "mp4v"), (".mkv", "mp4v")]:
                p = Path(td) / f"clip{ext}"
                wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), 30.0, (w, h))
                for f in frames:
                    wr.write(f)
                wr.release()

                svc = SharedCameraService(str(p))
                self.assertTrue(svc.open(), f"Failed to open {ext}")
                self.assertFalse(svc.is_live)
                decoded = list(svc.stream())
                svc.close()
                self.assertEqual(len(decoded), len(frames), f"Frame count mismatch for {ext}")
                ts_list = [ts for _, ts, _ in decoded]
                self.assertEqual(ts_list, sorted(ts_list))

    def test_rtsp_capture_uses_ffmpeg_timeouts_and_is_live(self):
        """RTSP sources must be live and pass CAP_FFMPEG open/read timeouts."""
        import cv2
        from unittest.mock import MagicMock, patch
        from app.capture.camera_service import SharedCameraService

        svc = SharedCameraService("rtsp://admin:secret@192.168.1.50:554/stream")
        self.assertTrue(svc.is_network_stream_source(svc.source))
        self.assertTrue(svc.is_live)

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        with patch("cv2.VideoCapture", return_value=fake_cap) as mock_vc:
            self.assertTrue(svc.open())
            args, _ = mock_vc.call_args
            self.assertEqual(args[1], cv2.CAP_FFMPEG)
            self.assertIn(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, args[2])
            self.assertIn(cv2.CAP_PROP_READ_TIMEOUT_MSEC, args[2])
            svc.close()

    def test_evidence_recorder_resizes_resolution_changed_frames(self):
        """Mid-buffer resolution changes (e.g. after RTSP reconnect) must resize cleanly."""
        import cv2, tempfile, numpy as np
        from pathlib import Path
        from app.capture.frame_buffer import RollingFrameBuffer
        from app.common_types import AttributionStatus, ConfirmedLitterEvent, DisposalEventType, RecognitionStatus
        from app.evidence.recorder import EvidenceRecorder

        buf = RollingFrameBuffer(max_seconds=12.0, assumed_fps=10.0)
        buf.append(10.0, np.zeros((240, 320, 3), dtype=np.uint8), 1)
        buf.append(11.0, np.zeros((480, 640, 3), dtype=np.uint8), 2)

        with tempfile.TemporaryDirectory() as td:
            rec = EvidenceRecorder(Path(td), buf, pre_event_seconds=2.0, post_event_seconds=2.0)
            evt = ConfirmedLitterEvent(
                event_id="evt_rtsp_res_0001",
                event_type=DisposalEventType.OPEN_GROUND_LITTERING,
                estimated_release_time="2026-12-01T00:00:10+00:00",
                confirmed_at="2026-12-01T00:00:11+00:00",
                estimated_release_timestamp=10.5,
                confirmed_timestamp=11.0,
                waste_category="recyclable",
                waste_confidence=0.75,
                waste_track_id="Waste_1",
                person_track_id="Person_1",
                recognized_person="Unknown",
                attribution_status=AttributionStatus.ATTRIBUTED,
                recognition_status=RecognitionStatus.UNKNOWN,
                ground_zone_id="open_ground_default",
            )
            rec.schedule_clip(evt, face_crop=None)
            flushed = rec.flush_all()
            self.assertEqual(len(flushed), 1)
            cap = cv2.VideoCapture(flushed[0].video_evidence_path)
            cnt = 0
            while cap.isOpened() and cap.read()[0]:
                cnt += 1
            cap.release()
            self.assertEqual(cnt, 2)

    def test_face_region_prediction_on_upper_body_person_rejected_before_tracking(self):
        """Face-region organic prediction on seated/upper-body Person_3 must be rejected before tracking."""
        import numpy as np
        import torch
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from app.common_types import BoundingBox
        from app.detection.waste_detector import WasteDetector
        from app.tracking.tracker import MultiObjectTrackingService

        wd = WasteDetector.__new__(WasteDetector)
        wd.confidence_threshold = 0.25
        wd.image_size = 416
        wd.device = "cpu"
        wd._torch = torch
        wd.class_names = {0: "organic", 1: "recyclable", 2: "residual"}
        wd.category_mapping = {}
        wd.last_error = None
        wd.inference_error_count = 0
        wd.last_rejections = []
        wd.rejection_stats = {
            "unknown_class": 0, "oversized": 0, "human_head_face": 0,
            "human_full_body": 0, "human_large_clothing": 0, "duplicate": 0,
        }
        class _FakeBoxes:
            def __init__(self, cls_t, conf_t, xyxy_t):
                self.cls = cls_t
                self.conf = conf_t
                self.xyxy = xyxy_t
            def __len__(self):
                return len(self.cls)

        boxes = _FakeBoxes(
            torch.tensor([0.0]),
            torch.tensor([0.62]),
            torch.tensor([[505.0, 175.0, 560.0, 235.0]]),
        )
        wd.model = MagicMock()
        wd.model.predict.return_value = [SimpleNamespace(boxes=boxes)]

        person_box = BoundingBox(480.0, 150.0, 585.0, 275.0)
        accepted = wd.detect(np.zeros((480, 640, 3), dtype=np.uint8), person_boxes=[person_box])
        self.assertEqual(accepted, [])
        self.assertEqual(wd.rejection_stats["human_head_face"], 1)
        self.assertEqual(wd.last_rejections[0]["reason"], "HUMAN_FACE_REGION")

        tracker = MultiObjectTrackingService(waste_high_thresh=0.25)
        _, tracked_waste = tracker.update([], accepted, 1, 100.0)
        self.assertEqual(tracked_waste, [])

    def test_genuine_held_bottle_and_wrapper_retained_near_seated_person(self):
        """Legitimate bottle and wrapper held beside/below a seated person must remain trackable."""
        import numpy as np
        import torch
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from app.common_types import BoundingBox
        from app.detection.waste_detector import WasteDetector
        from app.tracking.tracker import MultiObjectTrackingService

        wd = WasteDetector.__new__(WasteDetector)
        wd.confidence_threshold = 0.25
        wd.image_size = 416
        wd.device = "cpu"
        wd._torch = torch
        wd.class_names = {0: "organic", 1: "recyclable", 2: "residual"}
        wd.category_mapping = {}
        wd.last_error = None
        wd.inference_error_count = 0
        wd.last_rejections = []
        wd.rejection_stats = {
            "unknown_class": 0, "oversized": 0, "human_head_face": 0,
            "human_full_body": 0, "human_large_clothing": 0, "duplicate": 0,
        }
        class _FakeBoxes:
            def __init__(self, cls_t, conf_t, xyxy_t):
                self.cls = cls_t
                self.conf = conf_t
                self.xyxy = xyxy_t
            def __len__(self):
                return len(self.cls)

        boxes = _FakeBoxes(
            torch.tensor([1.0, 2.0]),
            torch.tensor([0.55, 0.44]),
            torch.tensor([
                [410.0, 250.0, 455.0, 340.0],  # bottle held beside person
                [585.0, 290.0, 625.0, 330.0],  # wrapper held near right hand
            ]),
        )
        wd.model = MagicMock()
        wd.model.predict.return_value = [SimpleNamespace(boxes=boxes)]

        person_box = BoundingBox(430.0, 120.0, 610.0, 420.0)
        accepted = wd.detect(np.zeros((480, 640, 3), dtype=np.uint8), person_boxes=[person_box])
        self.assertEqual(len(accepted), 2)

        tracker = MultiObjectTrackingService(waste_high_thresh=0.25)
        _, tracked_waste = tracker.update([], accepted, 1, 100.0)
        self.assertEqual(len(tracked_waste), 2)

    def test_active_person_track_protects_against_one_frame_person_detector_flicker(self):
        """A 1-frame PersonDetector miss must not expose a tracked person's face as waste."""
        import numpy as np
        from unittest.mock import MagicMock
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager
        from app.common_types import BoundingBox, Detection
        from app.coordination.coordinator import ApplicationCoordinator
        from app.tracking.tracker import MultiObjectTrackingService

        coord = ApplicationCoordinator.__new__(ApplicationCoordinator)
        coord.frame_count = 0
        coord.total_events = 0
        coord.inference_latency_ms = 0.0
        coord.processing_fps = 0.0
        coord._diagnostic_trace_path = None
        coord._telemetry = {}
        coord.camera = MagicMock()
        coord.camera.is_live = False
        coord.camera.buffer = MagicMock()
        coord.tracker = MultiObjectTrackingService(waste_high_thresh=0.25)
        coord.zones = ZoneManager(PROJECT_ROOT / "config" / "zones.yaml")
        coord.association_engine = PersonWasteAssociationEngine(coord.zones, emit_bin_disposal=False)
        coord.evidence_recorder = MagicMock()
        coord.evidence_recorder.check_pending.return_value = []
        coord.storage = MagicMock()
        coord._maybe_update_telemetry = MagicMock()
        coord._write_diagnostic_record = MagicMock()

        # Frame 1: Person detected
        coord.person_detector = MagicMock()
        coord.person_detector.detect.return_value = [
            Detection(0, "person", 0.90, BoundingBox(480.0, 150.0, 585.0, 275.0))
        ]
        coord.waste_detector = MagicMock()
        coord.waste_detector.last_error = None
        coord.waste_detector.detect.return_value = []
        coord._process_frame(np.zeros((480, 640, 3), dtype=np.uint8), 100.0, 1, None)

        # Frame 2: PersonDetector flickers (returns []), active Person_1 must still be passed
        coord.person_detector.detect.return_value = []
        coord._process_frame(np.zeros((480, 640, 3), dtype=np.uint8), 100.5, 2, None)
        _, kwargs = coord.waste_detector.detect.call_args
        self.assertEqual(len(kwargs["person_boxes"]), 1)

    def test_placing_package_on_desk_chair_or_shelf_never_emits_littering_event(self):
        """Placing an object on a calibrated raised_surface (desk, chair, shelf) emits 0 events."""
        import tempfile, yaml
        from pathlib import Path
        from app.association.association_engine import PersonWasteAssociationEngine
        from app.association.zones import ZoneManager
        from app.common_types import BoundingBox, TrackedObject

        cfg = {
            "zones": {
                "floor": {
                    "zone_id": "floor", "zone_type": "ground", "calibrated": True,
                    "is_normalized": True,
                    "polygon": [[0.0, 0.50], [1.0, 0.50], [1.0, 1.0], [0.0, 1.0]],
                },
                "desk_surface": {
                    "zone_id": "desk_surface", "zone_type": "raised_surface", "calibrated": True,
                    "is_normalized": True,
                    "polygon": [[0.10, 0.50], [0.60, 0.50], [0.60, 0.80], [0.10, 0.80]],
                },
                "chair_surface": {
                    "zone_id": "chair_surface", "zone_type": "furniture", "calibrated": True,
                    "is_normalized": True,
                    "polygon": [[0.65, 0.55], [0.90, 0.55], [0.90, 0.85], [0.65, 0.85]],
                },
            }
        }
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "zones.yaml"
            zp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            zm = ZoneManager(zp)
            engine = PersonWasteAssociationEngine(zm, min_holding_frames=2, stationary_duration_seconds=3.0, emit_bin_disposal=False)
            p = TrackedObject("Person_1", 1, "person", 0.92, BoundingBox(50, 40, 220, 420), 1, 100.0)
            events = []
            # Hold packaging (frames 1-3)
            for i in range(3):
                t = 100.0 + i * 0.4
                w = TrackedObject("Waste_14", 14, "recyclable", 0.65, BoundingBox(120, 180, 190, 250), i + 1, t)
                events.extend(engine.process_frame([p], [w], 640, 480, i + 1, t))
            # Place onto desk_surface (bottom-center ~ (340, 300) -> norm (0.53, 0.625)) and step back for 4.0s
            p_back = TrackedObject("Person_1", 1, "person", 0.92, BoundingBox(10, 40, 150, 420), 1, 100.0)
            for j in range(10):
                t = 101.5 + j * 0.45
                w = TrackedObject("Waste_14", 14, "recyclable", 0.65, BoundingBox(310, 260, 370, 300), j + 4, t)
                events.extend(engine.process_frame([p_back], [w], 640, 480, j + 4, t))
            self.assertEqual(events, [])
            self.assertEqual(engine._track_states["Waste_14"].last_rejection_reason, "GROUND_ZONE_INVALID")

            # Also verify chair_surface exclusion
            self.assertFalse(zm.is_in_ground_zone(BoundingBox(480, 280, 520, 340), 640, 480)[0])
            # While open floor outside raised surfaces is accepted
            ok, zid = zm.is_in_ground_zone(BoundingBox(220, 410, 270, 450), 640, 480)
            self.assertTrue(ok)
            self.assertEqual(zid, "floor")

    def test_camera_without_visible_floor_blocks_ground_contact(self):
        """A camera profile with visible_floor=false must never qualify detections as open ground."""
        import tempfile, yaml
        from pathlib import Path
        from app.association.zones import ZoneManager
        from app.common_types import BoundingBox

        cfg = {
            "zones": {
                "open_ground_default": {
                    "zone_id": "open_ground_default", "zone_type": "ground",
                    "is_normalized": True, "polygon": [[0.0, 0.25], [1.0, 0.25], [1.0, 1.0], [0.0, 1.0]],
                }
            },
            "camera_zones": {
                "0": {"visible_floor": False, "zones": {}}
            },
        }
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "zones.yaml"
            zp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            zm = ZoneManager(zp, source_key="0")
            self.assertFalse(zm.has_visible_floor)
            self.assertFalse(zm.is_in_ground_zone(BoundingBox(200, 300, 300, 420), 640, 480)[0])


if __name__ == "__main__":
    unittest.main()
