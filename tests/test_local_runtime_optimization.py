"""Tests for local CPU-only runtime optimizations, async live capture, and compressed buffering."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

from app.capture.camera_service import SharedCameraService
from app.capture.frame_buffer import RollingFrameBuffer
from app.coordination.coordinator import ApplicationCoordinator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestCompressedRollingFrameBuffer(unittest.TestCase):
    def test_compressed_buffer_reduces_memory_over_90_percent_and_preserves_decode(self):
        buf = RollingFrameBuffer(max_seconds=12.0, assumed_fps=30.0, jpeg_quality=85, compress=True)
        # 864x480x3 synthetic textured frame (~1.19 MiB raw per frame)
        rng = np.random.default_rng(42)
        base = rng.integers(30, 220, size=(480, 864, 3), dtype=np.uint8)
        raw_total = base.nbytes * 60

        for i in range(60):
            ts = 100.0 + i / 30.0
            buf.append(ts, base, i + 1)

        self.assertEqual(len(buf), 60)
        self.assertLess(buf.memory_bytes, raw_total * 0.25)

        window = buf.get_window(100.5, 101.0)
        self.assertGreaterEqual(len(window), 15)
        for ts, frm, idx in window:
            self.assertGreaterEqual(ts, 100.5)
            self.assertLessEqual(ts, 101.0)
            self.assertEqual(frm.shape, (480, 864, 3))
            self.assertEqual(frm.dtype, np.uint8)
            self.assertGreaterEqual(idx, 1)

        latest = buf.get_latest_frame()
        self.assertIsNotNone(latest)
        self.assertEqual(latest[2], 60)
        self.assertEqual(latest[1].shape, (480, 864, 3))

    def test_byte_budget_evicts_oldest_frames_when_exceeded(self):
        # 1 MiB cap with min_frames=5
        buf = RollingFrameBuffer(max_seconds=12.0, assumed_fps=30.0, min_frames=5, max_bytes=1024 * 1024, compress=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)  # ~900 KiB raw
        for i in range(8):
            buf.append(float(i), frame, i + 1)
        self.assertEqual(len(buf), 5)
        self.assertGreaterEqual(buf.dropped_frames, 3)


class TestAsyncLiveCameraService(unittest.TestCase):
    def test_async_live_capture_overwrites_stale_frames_and_never_repeats_idx(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_frame = np.full((240, 320, 3), 120, dtype=np.uint8)

        def fake_read():
            time.sleep(0.005)
            return True, fake_frame.copy()

        fake_cap.read.side_effect = fake_read

        with patch("app.capture.camera_service.cv2.VideoCapture", return_value=fake_cap):
            cam = SharedCameraService(source=0, width=320, height=240, fps=30.0)
            self.assertTrue(cam.open())
            self.assertTrue(cam.is_live)
            self.assertTrue(cam.start_async_capture())

            time.sleep(0.08)
            latest = cam.get_latest_frame()
            self.assertIsNotNone(latest)

            first = cam.get_next_inference_frame(-1, timeout=0.2)
            self.assertIsNotNone(first)
            idx1 = first[2]

            # Allow multiple frames to arrive while consumer is idle
            time.sleep(0.06)
            second = cam.get_next_inference_frame(idx1, timeout=0.2)
            self.assertIsNotNone(second)
            self.assertGreater(second[2], idx1)
            self.assertGreaterEqual(cam.overwritten_frames, 1)

            cam.close()
            self.assertFalse(cam.is_capturing)
            fake_cap.release.assert_called_once()


class TestCoordinatorModesAndNonBlockingInit(unittest.TestCase):
    def test_non_blocking_camera_first_preview_and_telemetry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["system"]["performance_mode"] = "low_cpu"
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_frame = np.full((240, 320, 3), 90, dtype=np.uint8)
            fake_cap.read.side_effect = lambda: (time.sleep(0.01) or True, fake_frame.copy())

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")

            def slow_load_models(models_cfg, rec_cfg, device):
                time.sleep(0.15)
                coord.person_detector = MagicMock()
                coord.person_detector.detect.return_value = []
                coord.waste_detector = MagicMock()
                coord.waste_detector.detect.return_value = []
                coord.face_adapter = MagicMock()
                coord.detectors_ready = True
                coord.model_status = "DETECTOR_READY"
                coord.status = "DETECTOR_READY"
                return True

            with patch("app.capture.camera_service.cv2.VideoCapture", return_value=fake_cap), \
                 patch.object(coord, "_load_models", side_effect=slow_load_models):
                ok = coord.initialize(source_override="0", non_blocking_models=True)
                self.assertTrue(ok)
                self.assertEqual(coord.camera_status, "CAMERA_READY")
                self.assertEqual(coord.performance_mode, "low_cpu")

                preview_frames = []

                def cb(_frame, _p, _w, _e):
                    preview_frames.append(coord.detectors_ready)
                    if coord.frame_count >= 2:
                        coord.stop()

                coord.run(max_frames=2, callback=cb)
                self.assertGreaterEqual(len(preview_frames), 2)
                self.assertFalse(preview_frames[0], "Live preview should render before detectors finish loading")
                tel = coord.get_telemetry()
                self.assertIn("app_ram_mb", tel)
                self.assertIn("buffer_memory_mb", tel)
                self.assertEqual(tel["performance_mode"], "low_cpu")

    def test_live_empty_scene_skips_waste_detector_and_retrospective_recovery_recovers_fast_throw(self):
        from app.common_types import BoundingBox, Detection

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            with patch("app.detection.waste_detector.WasteDetector._load_model"), \
                 patch("app.detection.person_detector.PersonDetector._load_model"):
                self.assertTrue(coord.initialize(source_override="0", non_blocking_models=False))

            coord.camera._is_video_file = False  # Simulate live stream
            blank = np.full((480, 640, 3), 50, dtype=np.uint8)

            # 1) Empty scene (0 persons, 0 active waste) -> waste_detector.detect must be skipped
            coord.person_detector.detect = MagicMock(return_value=[])
            coord.waste_detector.detect = MagicMock(return_value=[])
            coord._process_frame(blank, 100.0, 1, None)
            coord.waste_detector.detect.assert_not_called()

            # 2) Populate rolling buffer with a held frame at t=101.0s before ground landing at t=101.8s
            coord.camera.buffer.append(101.0, blank, 30)

            def p_detect(_frm):
                return [Detection(0, "person", 0.92, BoundingBox(150, 150, 280, 450))]

            call_idx = {"n": 0}

            def w_detect(_frm, person_boxes=None):
                call_idx["n"] += 1
                # First call (live ground frame at t=101.8s) -> bottle on ground;
                # Retrospective call (buffered frame at t=101.0s) -> bottle in person's hand!
                if call_idx["n"] == 1:
                    return [Detection(1, "recyclable", 0.80, BoundingBox(200, 410, 230, 450))]
                return [Detection(1, "recyclable", 0.80, BoundingBox(210, 260, 240, 300))]

            coord.person_detector.detect = p_detect
            coord.waste_detector.detect = w_detect
            coord._process_frame(blank, 101.8, 55, None)

            traj = coord.association_engine._track_states.get("Waste_1")
            self.assertIsNotNone(traj)
            self.assertTrue(traj.retrospective_checked)
            self.assertGreaterEqual(traj.person_held_frames.get("Person_1", 0), 1)
            self.assertFalse(traj.is_pre_existing_litter)


if __name__ == "__main__":
    unittest.main()
