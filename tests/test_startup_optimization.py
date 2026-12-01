"""Focused startup, lazy-import, deferred-face-init, and failure-path tests."""

from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestStartupOptimization(unittest.TestCase):
    def test_main_and_menu_import_do_not_load_heavy_ml_libraries(self):
        code = (
            "import sys; sys.path.insert(0, r'" + str(PROJECT_ROOT) + "'); "
            "import main; from app.ui.operator_menu import OperatorMenu; "
            "heavy = [m for m in ('torch', 'ultralytics', 'insightface', 'onnxruntime', 'cv2') if m in sys.modules]; "
            "print(','.join(heavy)); "
            "assert not heavy, f'Unexpected heavy imports at startup: {heavy}'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)

    def test_detector_ready_does_not_initialize_face_recognition(self):
        from app.coordination.coordinator import ApplicationCoordinator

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
                 patch("app.detection.person_detector.PersonDetector._load_model"), \
                 patch("app.recognition.face_adapter.FaceRecognitionAdapter.initialize") as mock_face_init:
                ok = coord.initialize(source_override="0", non_blocking_models=False)
                self.assertTrue(ok)
                self.assertTrue(coord.detectors_ready)
                self.assertEqual(coord.model_status, "DETECTOR_READY")
                mock_face_init.assert_not_called()

                # Trigger on-demand face initialization when an event is confirmed
                coord._ensure_face_adapter_ready()
                mock_face_init.assert_called_once()
                # Second event must not re-initialize
                coord._ensure_face_adapter_ready()
                mock_face_init.assert_called_once()

    def test_each_detector_initialized_exactly_once_and_clean_shutdown_during_loading(self):
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_frame = np.full((240, 320, 3), 80, dtype=np.uint8)
            fake_cap.read.side_effect = lambda: (time.sleep(0.01) or True, fake_frame.copy())

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            init_counts = {"person": 0, "waste": 0}

            def slow_person(_self):
                init_counts["person"] += 1
                time.sleep(0.12)

            def slow_waste(_self):
                init_counts["waste"] += 1
                time.sleep(0.12)

            with patch("app.capture.camera_service.cv2.VideoCapture", return_value=fake_cap), \
                 patch("app.detection.person_detector.PersonDetector._load_model", slow_person), \
                 patch("app.detection.waste_detector.WasteDetector._load_model", slow_waste):
                self.assertTrue(coord.initialize(source_override="0", non_blocking_models=True))
                self.assertEqual(coord.camera_status, "CAMERA_READY")
                time.sleep(0.03)
                # Shut down cleanly while models are still loading
                coord.stop()
                self.assertFalse(coord.is_running)
                self.assertFalse(coord.camera.is_capturing)
                self.assertLessEqual(init_counts["person"], 1)
                self.assertLessEqual(init_counts["waste"], 1)

    def test_failure_paths_missing_models_and_unavailable_camera(self):
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")

            # Missing person model
            cfg_p = dict(cfg)
            cfg_p["models"] = {**cfg["models"], "person": {**cfg["models"]["person"], "model_path": str(tmp / "no_person.pt")}}
            p_path = tmp / "missing_person.yaml"
            p_path.write_text(yaml.safe_dump(cfg_p), encoding="utf-8")
            coord_p = ApplicationCoordinator(settings_path=p_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertFalse(coord_p.initialize(source_override="0"))
            self.assertEqual(coord_p.status, "ERROR")

            # Unavailable camera in non-blocking mode
            ok_path = tmp / "ok.yaml"
            ok_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            bad_cap = MagicMock()
            bad_cap.isOpened.return_value = False
            coord_c = ApplicationCoordinator(settings_path=ok_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            with patch("app.capture.camera_service.cv2.VideoCapture", return_value=bad_cap):
                self.assertFalse(coord_c.initialize(source_override="9", non_blocking_models=True))
                self.assertEqual(coord_c.camera_status, "ERROR")
                self.assertEqual(coord_c.status, "ERROR")

    def test_in_process_workflow_reuses_detector_instances_and_warmup_idempotent(self):
        from app.coordination.coordinator import ApplicationCoordinator, clear_detector_cache

        clear_detector_cache()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            c1 = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            c2 = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            self.assertTrue(c1.initialize(source_override="0", non_blocking_models=False))
            self.assertTrue(c2.initialize(source_override="0", non_blocking_models=False))
            self.assertIs(c1.person_detector, c2.person_detector)
            self.assertIs(c1.waste_detector, c2.waste_detector)
            # Warmup is idempotent once warmed
            c1.person_detector.warmup()
            self.assertEqual(c1.person_detector.warmup(), 0.0)

    def test_prerecorded_video_never_consumes_frames_before_delayed_models_ready(self):
        import cv2
        from app.common_types import BoundingBox, Detection
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid_path = tmp / "pos_short.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
            blank = np.full((480, 640, 3), 60, dtype=np.uint8)
            for _ in range(150):
                writer.write(blank)
            writer.release()

            with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["evidence"]["output_dir"] = str(tmp / "evidence")
            cfg["storage"]["csv_path"] = str(tmp / "events.csv")
            cfg_path = tmp / "settings.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=PROJECT_ROOT / "config" / "zones.yaml")
            coord.prefer_non_blocking_models = True  # Even if caller requests non-blocking, video file must block

            orig_load = coord._load_models
            load_state = {"camera_opened_during_load": False}

            def delayed_load(m_cfg, r_cfg, dev):
                time.sleep(0.20)
                load_state["camera_opened_during_load"] = coord.camera.is_opened
                return orig_load(m_cfg, r_cfg, dev)

            with patch.object(coord, "_load_models", side_effect=delayed_load):
                self.assertTrue(coord.initialize(source_override=str(vid_path), non_blocking_models=True))
            self.assertFalse(load_state["camera_opened_during_load"], "Video file must not open/consume frames before models load")
            self.assertTrue(coord.detectors_ready)

            n = {"i": 0}

            def mock_p(_frm):
                n["i"] += 1
                idx = n["i"]
                if idx < 35:
                    return [Detection(0, "person", 0.92, BoundingBox(100, 120, 220, 420))]
                return [Detection(0, "person", 0.92, BoundingBox(450, 120, 570, 420))]

            def mock_w(_frm, person_boxes=None):
                idx = n["i"]
                if 5 <= idx <= 25:
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, 240, 180, 280))]
                if 26 <= idx <= 35:
                    y = 280 + (idx - 25) * 10.0
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, y, 180, y + 40))]
                if idx > 35:
                    return [Detection(1, "recyclable", 0.85, BoundingBox(150, 380, 180, 420))]
                return []

            coord.person_detector.detect = mock_p
            coord.waste_detector.detect = mock_w
            coord.run()
            self.assertEqual(coord.frame_count, 150)
            self.assertEqual(coord.total_events, 1)

    def test_diagnostic_mode_isolates_outputs_and_records_candidate_trace(self):
        import json
        import cv2
        from app.common_types import BoundingBox, Detection
        from app.coordination.coordinator import ApplicationCoordinator

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid_path = tmp / "diag_short.mp4"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
            blank = np.full((480, 640, 3), 60, dtype=np.uint8)
            for _ in range(10):
                writer.write(blank)
            writer.release()

            diag_dir = tmp / "diag_out"
            coord = ApplicationCoordinator(
                settings_path=PROJECT_ROOT / "config" / "settings.yaml",
                zones_path=PROJECT_ROOT / "config" / "zones.yaml",
            )
            coord.enable_diagnostics(diag_dir, max_records=5)
            self.assertTrue(coord.initialize(source_override=str(vid_path)))
            self.assertEqual(coord.storage.csv_path, diag_dir / "events.csv")
            self.assertEqual(coord.evidence_recorder.evidence_dir, diag_dir / "evidence")

            coord.person_detector.detect = lambda _f: [Detection(0, "person", 0.9, BoundingBox(100, 120, 220, 420))]
            coord.waste_detector.detect = lambda _f, person_boxes=None: [Detection(1, "recyclable", 0.8, BoundingBox(150, 240, 180, 280))]
            coord.run()

            trace_file = diag_dir / "candidate_trace.jsonl"
            self.assertTrue(trace_file.is_file())
            lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 5)  # Bounded by max_records=5
            rec = json.loads(lines[0])
            self.assertIn("capture_frame_idx", rec)
            self.assertIn("interval_since_prev_s", rec)
            self.assertIn("waste", rec)
            self.assertEqual(rec["waste"][0]["held_frames"].get("Person_1"), 1)


if __name__ == "__main__":
    unittest.main()
