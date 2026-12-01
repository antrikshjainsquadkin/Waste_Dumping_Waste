"""Application Coordinator orchestrating camera, detectors, tracking, association, recognition, and storage."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import yaml

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.capture.camera_service import SharedCameraService
from app.common_types import ConfirmedLitterEvent, TrackedObject
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.evidence.recorder import EvidenceRecorder
from app.recognition.face_adapter import FaceRecognitionAdapter
from app.storage.csv_storage import CSVEventStorage
from app.tracking.tracker import MultiObjectTrackingService

logger = logging.getLogger(__name__)

_DETECTOR_CACHE_LOCK = threading.Lock()
_DETECTOR_CACHE: Dict[tuple, Any] = {}


def clear_detector_cache() -> None:
    """Clear cached in-process detector instances (primarily for tests)."""
    with _DETECTOR_CACHE_LOCK:
        _DETECTOR_CACHE.clear()

PERFORMANCE_MODES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "num_threads": 2,
        "min_inference_interval_s": 0.0,
        "jpeg_quality": 85,
        "max_buffer_bytes": 64 * 1024 * 1024,
    },
    "low_cpu": {
        "num_threads": 1,
        "min_inference_interval_s": 0.20,
        "jpeg_quality": 80,
        "max_buffer_bytes": 48 * 1024 * 1024,
    },
    "responsive": {
        "num_threads": 2,
        "min_inference_interval_s": 0.0,
        "jpeg_quality": 85,
        "max_buffer_bytes": 64 * 1024 * 1024,
    },
}


class ApplicationCoordinator:
    """Coordinates the integrated Waste Detection and Face Recognition pipeline."""

    def __init__(
        self,
        settings_path: str | Path = "config/settings.yaml",
        zones_path: str | Path = "config/zones.yaml",
    ) -> None:
        self.settings_path = Path(settings_path)
        self.zones_path = Path(zones_path)
        self.config: dict = {}
        self._load_settings()

        # Core services
        self.camera: Optional[SharedCameraService] = None
        self.waste_detector: Optional[WasteDetector] = None
        self.person_detector: Optional[PersonDetector] = None
        self.tracker: Optional[MultiObjectTrackingService] = None
        self.zones: Optional[ZoneManager] = None
        self.association_engine: Optional[PersonWasteAssociationEngine] = None
        self.face_adapter: Optional[FaceRecognitionAdapter] = None
        self.evidence_recorder: Optional[EvidenceRecorder] = None
        self.storage: Optional[CSVEventStorage] = None

        self.is_running = False
        self.frame_count = 0
        self.total_events = 0
        self.processing_fps = 0.0
        self.inference_latency_ms = 0.0

        # Lifecycle state machine
        self.status = "IDLE"
        self.camera_status = "IDLE"
        self.model_status = "IDLE"
        self.detectors_ready = False
        self.prefer_non_blocking_models = False
        self.performance_mode = "balanced"
        self._num_threads = 2
        self._min_inference_interval_s = 0.0
        self._high_mem_warn_pct = 92.0
        self._last_mem_warn_ts = 0.0

        self._model_thread: Optional[threading.Thread] = None
        self._warmup_on_load: bool = False
        self._face_lock = threading.Lock()
        self._face_init_attempted = False

        # Optional isolated live-camera diagnostic tracing
        self._diagnostic_dir: Optional[Path] = None
        self._diagnostic_trace_path: Optional[Path] = None
        self._diagnostic_records_written: int = 0
        self._diagnostic_max_records: int = 600
        self._prev_processed_ts: Optional[float] = None
        self._detector_ready_logged: bool = False

        self._telemetry_lock = threading.Lock()
        self._last_telemetry_ts = 0.0
        self._process = psutil.Process(os.getpid()) if psutil is not None else None
        if self._process is not None:
            try:
                self._process.cpu_percent(interval=None)
            except Exception:
                pass
        self._telemetry: Dict[str, Any] = {
            "camera_status": "IDLE",
            "model_status": "IDLE",
            "capture_fps": 0.0,
            "inference_fps": 0.0,
            "inference_latency_ms": 0.0,
            "cpu_percent": 0.0,
            "app_ram_mb": 0.0,
            "system_available_ram_mb": 0.0,
            "system_ram_percent": 0.0,
            "overwritten_frames": 0,
            "buffer_memory_mb": 0.0,
            "buffer_dropped_frames": 0,
            "performance_mode": self.performance_mode,
            "high_memory_pressure": False,
        }

    def enable_diagnostics(self, output_dir: str | Path, max_records: int = 600) -> Path:
        """Enable bounded candidate-level JSONL diagnostics in an isolated directory."""
        diag_dir = Path(output_dir)
        diag_dir.mkdir(parents=True, exist_ok=True)
        (diag_dir / "evidence").mkdir(parents=True, exist_ok=True)
        self._diagnostic_dir = diag_dir
        self._diagnostic_trace_path = diag_dir / "candidate_trace.jsonl"
        self._diagnostic_records_written = 0
        self._diagnostic_max_records = max(1, int(max_records))
        return diag_dir

    def _load_settings(self) -> None:
        """Load YAML configuration."""
        if not self.settings_path.is_file():
            raise FileNotFoundError(f"Configuration not found at {self.settings_path}")
        with open(self.settings_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}

    def _configure_runtime_mode(self, sys_cfg: dict) -> Dict[str, Any]:
        mode = str(sys_cfg.get("performance_mode", "balanced")).strip().lower()
        if mode not in PERFORMANCE_MODES:
            logger.warning("Unknown performance_mode '%s'; falling back to 'balanced'.", mode)
            mode = "balanced"
        self.performance_mode = mode
        mode_cfg = dict(PERFORMANCE_MODES[mode])

        if mode == "low_cpu":
            num_threads = int(sys_cfg.get("cpu_threads") or mode_cfg["num_threads"])
            self._min_inference_interval_s = float(
                sys_cfg.get("low_cpu_min_interval_seconds", mode_cfg["min_inference_interval_s"])
            )
        else:
            num_threads = int(sys_cfg.get("cpu_threads") or sys_cfg.get("num_threads") or mode_cfg["num_threads"])
            self._min_inference_interval_s = float(mode_cfg["min_inference_interval_s"])

        self._num_threads = max(1, num_threads)
        self._high_mem_warn_pct = float(sys_cfg.get("high_memory_warning_percent", 92.0))

        try:
            cv2.setNumThreads(1 if mode == "low_cpu" else min(2, self._num_threads))
        except Exception:
            pass

        return mode_cfg

    def _apply_torch_threads(self) -> None:
        try:
            import torch

            torch.set_num_threads(self._num_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            logger.info(
                "Configured PyTorch CPU threads=%d (mode=%s, min_interval=%.2fs)",
                self._num_threads,
                self.performance_mode,
                self._min_inference_interval_s,
            )
        except Exception as e:
            logger.warning("Could not configure PyTorch threads: %s", e)

    def _ensure_face_adapter_ready(self) -> None:
        """Lazily initialize InsightFace only on demand when a littering event is confirmed."""
        if self.face_adapter is None:
            return
        with self._face_lock:
            if self._face_init_attempted or getattr(self.face_adapter, "_is_initialized", False):
                return
            self._face_init_attempted = True
            logger.info("Confirmed littering event triggered deferred FaceRecognitionAdapter initialization...")
            self.face_adapter.initialize()

    def _load_models(self, models_cfg: dict, rec_cfg: dict, device: str, warmup: Optional[bool] = None) -> bool:
        """Instantiate or reuse required person/waste detectors (face recognition deferred until event)."""
        try:
            self._apply_torch_threads()

            import app.detection.waste_detector as wd_mod
            import app.detection.person_detector as pd_mod

            can_cache = (
                not hasattr(wd_mod.YOLO, "mock_calls")
                and not hasattr(pd_mod.YOLO, "mock_calls")
                and not hasattr(WasteDetector._load_model, "mock_calls")
                and not hasattr(PersonDetector._load_model, "mock_calls")
            )

            w_cfg = models_cfg.get("waste", {})
            w_path = str(Path(w_cfg.get("model_path", "models/waste/waste_detection_yolo11m.pt")).resolve())
            w_conf = float(w_cfg.get("confidence_threshold", 0.25))
            w_imgsz = int(w_cfg.get("image_size", 416))
            w_sha = w_cfg.get("expected_sha256")
            w_map = w_cfg.get("category_mapping")
            w_key = (
                "waste",
                w_path,
                w_conf,
                w_imgsz,
                str(device),
                w_sha,
                tuple(sorted(w_map.items())) if isinstance(w_map, dict) else None,
            )

            p_cfg = models_cfg.get("person", {})
            p_path = str(Path(p_cfg.get("model_path", "models/person/person_detector.pt")).resolve())
            p_conf = float(p_cfg.get("confidence_threshold", 0.35))
            p_imgsz = int(p_cfg.get("image_size", 416))
            p_cid = int(p_cfg.get("person_class_id", 0))
            p_key = ("person", p_path, p_conf, p_imgsz, str(device), p_cid)

            with _DETECTOR_CACHE_LOCK:
                self.waste_detector = _DETECTOR_CACHE.get(w_key) if can_cache else None
                if self.waste_detector is None:
                    self.waste_detector = WasteDetector(
                        model_path=w_cfg.get("model_path", "models/waste/waste_detection_yolo11m.pt"),
                        confidence_threshold=w_conf,
                        image_size=w_imgsz,
                        device=device,
                        verify_sha256=True,
                        expected_sha256=w_sha,
                        category_mapping=w_map,
                    )
                    if can_cache:
                        _DETECTOR_CACHE[w_key] = self.waste_detector
                else:
                    logger.info("Reusing cached WasteDetector instance (%s).", w_path)

                self.person_detector = _DETECTOR_CACHE.get(p_key) if can_cache else None
                if self.person_detector is None:
                    self.person_detector = PersonDetector(
                        model_path=p_cfg.get("model_path", "models/person/person_detector.pt"),
                        confidence_threshold=p_conf,
                        image_size=p_imgsz,
                        device=device,
                        person_class_id=p_cid,
                    )
                    if can_cache:
                        _DETECTOR_CACHE[p_key] = self.person_detector
                else:
                    logger.info("Reusing cached PersonDetector instance (%s).", p_path)

            do_warmup = self._warmup_on_load if warmup is None else bool(warmup)
            if do_warmup:
                self.model_status = "MODEL_WARMUP"
                self.status = "MODEL_WARMUP"
                self.person_detector.warmup()
                self.waste_detector.warmup()

            # Construct lightweight adapter config without loading InsightFace yet
            self.face_adapter = FaceRecognitionAdapter(
                faces_json_path=rec_cfg.get("faces_json_path", "data/faces.json"),
                model_name=rec_cfg.get("model_name", "buffalo_s"),
                similarity_threshold=rec_cfg.get("similarity_threshold", 0.50),
                ambiguity_margin=rec_cfg.get("ambiguity_margin", 0.03),
                min_det_score=rec_cfg.get("min_det_score", 0.35),
                min_face_size_px=rec_cfg.get("min_face_size_px", 30),
                min_sharpness=rec_cfg.get("min_sharpness", 12.0),
            )
            self._face_init_attempted = False

            self.detectors_ready = True
            self.model_status = "DETECTOR_READY"
            self.status = "LIVE_DETECTION_READY" if (self.camera and self.camera.is_live) else "DETECTOR_READY"
            logger.info("Person and waste detectors ready (face recognition deferred until event).")
            return True
        except Exception as e:
            logger.exception("Failed loading models: %s", e)
            self.detectors_ready = False
            self.model_status = "ERROR"
            self.status = "ERROR"
            return False

    def initialize(
        self,
        source_override: Optional[str] = None,
        non_blocking_models: Optional[bool] = None,
    ) -> bool:
        """Instantiate and initialize pipeline components (camera-first when non-blocking)."""
        logger.info("Initializing Waste_dumping_v2 System...")
        sys_cfg = self.config.get("system", {})
        cam_cfg = self.config.get("camera", {})
        models_cfg = self.config.get("models", {})
        track_cfg = self.config.get("tracking", {})
        assoc_cfg = self.config.get("association", {})
        rec_cfg = self.config.get("recognition", {})
        evi_cfg = self.config.get("evidence", {})
        stor_cfg = self.config.get("storage", {})

        # 0. Deployment Preflight & Product Event Boundary Enforcement
        if assoc_cfg.get("emit_bin_disposal", False):
            logger.error(
                "Configuration error in %s: association.emit_bin_disposal=True is not permitted; "
                "this deployment supports OPEN_GROUND_LITTERING only.",
                self.settings_path,
            )
            self.status = "ERROR"
            return False

        waste_model_path = Path(models_cfg.get("waste", {}).get("model_path", "models/waste/waste_detection_yolo11m.pt"))
        person_model_path = Path(models_cfg.get("person", {}).get("model_path", "models/person/person_detector.pt"))
        if not waste_model_path.is_file():
            logger.error("Preflight failed (%s -> models.waste.model_path): file not found: %s", self.settings_path, waste_model_path)
            self.status = "ERROR"
            return False
        if not person_model_path.is_file():
            logger.error("Preflight failed (%s -> models.person.model_path): file not found: %s", self.settings_path, person_model_path)
            self.status = "ERROR"
            return False

        try:
            Path(evi_cfg.get("output_dir", "data/evidence")).mkdir(parents=True, exist_ok=True)
            Path(stor_cfg.get("csv_path", "data/events.csv")).parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error("Preflight failed creating output directories (%s): %s", self.settings_path, e)
            self.status = "ERROR"
            return False

        mode_cfg = self._configure_runtime_mode(sys_cfg)

        # 1. Camera service (camera-first)
        source = source_override or cam_cfg.get("default_source", "0")
        jpeg_quality = int(cam_cfg.get("buffer_jpeg_quality", mode_cfg["jpeg_quality"]))
        max_buffer_bytes = int(cam_cfg.get("buffer_max_bytes", mode_cfg["max_buffer_bytes"]))

        self.camera_status = "CAMERA_CONNECTING"
        self.status = "CAMERA_CONNECTING"
        self.camera = SharedCameraService(
            source=source,
            width=cam_cfg.get("width", 640),
            height=cam_cfg.get("height", 480),
            fps=cam_cfg.get("fps", 30.0),
            buffer_duration_seconds=cam_cfg.get("buffer_duration_seconds", 12.0),
            jpeg_quality=jpeg_quality,
            max_buffer_bytes=max_buffer_bytes,
        )

        # 2. Tracker, Zone Manager, Association Engine, Evidence & Storage
        waste_conf_thresh = float(models_cfg.get("waste", {}).get("confidence_threshold", 0.25))
        track_high = float(track_cfg.get("track_high_thresh", 0.30))
        self.tracker = MultiObjectTrackingService(
            high_thresh=track_high,
            low_thresh=track_cfg.get("track_low_thresh", 0.10),
            match_thresh=track_cfg.get("match_thresh", 0.70),
            track_buffer=track_cfg.get("track_buffer", 30),
            waste_high_thresh=min(track_high, waste_conf_thresh),
        )

        self.zones = ZoneManager(self.zones_path, source_key=str(source))
        self.association_engine = PersonWasteAssociationEngine(
            zone_manager=self.zones,
            holding_max_distance_px=assoc_cfg.get("holding_max_distance_px", 160.0),
            holding_iou_threshold=assoc_cfg.get("holding_iou_threshold", 0.05),
            min_holding_frames=assoc_cfg.get("min_holding_frames", 2),
            separation_distance_delta_px=assoc_cfg.get("separation_distance_delta_px", 20.0),
            stationary_duration_seconds=assoc_cfg.get("stationary_duration_seconds", 3.0),
            event_cooldown_seconds=assoc_cfg.get("event_cooldown_seconds", 4.0),
            ambiguity_margin_px=assoc_cfg.get("ambiguity_margin_px", 35.0),
            emit_bin_disposal=False,
        )

        evi_dir = (self._diagnostic_dir / "evidence") if self._diagnostic_dir else Path(evi_cfg.get("output_dir", "data/evidence"))
        csv_file = (self._diagnostic_dir / "events.csv") if self._diagnostic_dir else Path(stor_cfg.get("csv_path", "data/events.csv"))

        self.evidence_recorder = EvidenceRecorder(
            evidence_dir=evi_dir,
            frame_buffer=self.camera.buffer,
            pre_event_seconds=evi_cfg.get("pre_event_seconds", 5.0),
            post_event_seconds=evi_cfg.get("post_event_seconds", 5.0),
            codec=evi_cfg.get("video_codec", "mp4v"),
        )
        self.storage = CSVEventStorage(csv_file)

        device = sys_cfg.get("device", "cpu")
        self.detectors_ready = False
        is_file_source = SharedCameraService.is_video_file_source(source)
        use_non_blocking = (
            (self.prefer_non_blocking_models if non_blocking_models is None else bool(non_blocking_models))
            and (not is_file_source)
        )

        if use_non_blocking:
            if not self.camera.open():
                self.camera_status = "ERROR"
                self.status = "ERROR"
                return False
            self.camera_status = "CAMERA_READY"
            self.status = "CAMERA_READY"
            if self.camera.is_live:
                self.camera.start_async_capture()
                self.model_status = "MODELS_LOADING"
                self.status = "MODELS_LOADING"
                self._warmup_on_load = True
                self._model_thread = threading.Thread(
                    target=self._load_models,
                    args=(models_cfg, rec_cfg, device),
                    name="ModelLoaderWorker",
                    daemon=True,
                )
                self._model_thread.start()
                return True

        self.model_status = "MODELS_LOADING"
        self.status = "MODELS_LOADING"
        if not self._load_models(models_cfg, rec_cfg, device):
            return False

        logger.info("All pipeline components initialized successfully.")
        return True

    def _maybe_update_telemetry(self, force: bool = False) -> Dict[str, Any]:
        """Refresh lightweight 1Hz CPU/RAM/FPS/buffer telemetry."""
        now = time.monotonic()
        with self._telemetry_lock:
            if not force and (now - self._last_telemetry_ts) < 1.0:
                return dict(self._telemetry)
            self._last_telemetry_ts = now

            cpu_pct = 0.0
            app_ram_mb = 0.0
            sys_avail_mb = 0.0
            sys_ram_pct = 0.0
            if self._process is not None and psutil is not None:
                try:
                    cpu_pct = float(self._process.cpu_percent(interval=None))
                    app_ram_mb = self._process.memory_info().rss / (1024.0 * 1024.0)
                    vm = psutil.virtual_memory()
                    sys_avail_mb = vm.available / (1024.0 * 1024.0)
                    sys_ram_pct = float(vm.percent)
                except Exception:
                    pass

            high_mem = sys_ram_pct >= self._high_mem_warn_pct
            if high_mem and (now - self._last_mem_warn_ts) >= 10.0:
                self._last_mem_warn_ts = now
                logger.warning(
                    "High system memory pressure: %.1f%% used (%.0f MiB available). "
                    "Consider performance_mode='low_cpu'.",
                    sys_ram_pct,
                    sys_avail_mb,
                )

            cap_fps = self.camera.capture_fps if self.camera else 0.0
            overwritten = self.camera.overwritten_frames if self.camera else 0
            buf_mb = self.camera.buffer.memory_mb if self.camera else 0.0
            buf_dropped = self.camera.buffer.dropped_frames if self.camera else 0

            self._telemetry = {
                "camera_status": self.camera_status,
                "model_status": self.model_status,
                "capture_fps": round(cap_fps, 2),
                "inference_fps": round(self.processing_fps, 2),
                "inference_latency_ms": round(self.inference_latency_ms, 1),
                "cpu_percent": round(cpu_pct, 1),
                "app_ram_mb": round(app_ram_mb, 1),
                "system_available_ram_mb": round(sys_avail_mb, 1),
                "system_ram_percent": round(sys_ram_pct, 1),
                "overwritten_frames": overwritten,
                "buffer_memory_mb": round(buf_mb, 2),
                "buffer_dropped_frames": buf_dropped,
                "performance_mode": self.performance_mode,
                "high_memory_pressure": high_mem,
            }
            return dict(self._telemetry)

    def get_telemetry(self) -> Dict[str, Any]:
        """Return the latest 1Hz telemetry snapshot."""
        return self._maybe_update_telemetry(force=False)

    def _try_retrospective_holding_recovery(
        self,
        tracked_persons: List[TrackedObject],
        tracked_waste: List[TrackedObject],
        current_ts: float,
    ) -> None:
        """Bounded (<=3 buffered frames) holding recovery for fast throws missed at low live FPS."""
        if not self.camera or not self.association_engine or not self.person_detector or not self.waste_detector:
            return

        candidates = []
        for w in tracked_waste:
            traj = self.association_engine._track_states.get(w.track_id)
            if traj is None:
                continue
            if (
                not traj.retrospective_checked
                and not traj.person_held_frames
                and not traj.is_pre_existing_litter
                and traj.initial_unheld_frames == 1
            ):
                candidates.append((w, traj))

        if not candidates:
            return

        buf_frames = self.camera.buffer.get_window(current_ts - 1.5, current_ts - 0.15)
        if not buf_frames:
            for _, traj in candidates:
                traj.retrospective_checked = True
            return

        # Sample at most 3 evenly spaced buffered frames to keep CPU bounded
        if len(buf_frames) > 3:
            indices = [0, len(buf_frames) // 2, len(buf_frames) - 1]
            sampled = [buf_frames[i] for i in indices]
        else:
            sampled = buf_frames

        holding_max_dist = self.association_engine.holding_max_dist
        for b_ts, b_frame, _ in sampled:
            p_dets = self.person_detector.detect(b_frame)
            if not p_dets:
                continue
            w_dets = self.waste_detector.detect(b_frame, person_boxes=[p.bbox for p in p_dets])
            if not w_dets:
                continue

            for w_curr, traj in candidates:
                for wd in w_dets:
                    dy = w_curr.bbox.center[1] - wd.bbox.center[1]
                    if dy < -30.0 or wd.bbox.distance_to(w_curr.bbox) > 360.0:
                        continue
                    for pd in p_dets:
                        dist = wd.bbox.distance_to(pd.bbox)
                        py1, ph = pd.bbox.y1, pd.bbox.height
                        wy = wd.bbox.center[1]
                        in_hand = (py1 <= wy <= py1 + 0.85 * ph) and (
                            dist <= holding_max_dist
                            or wd.bbox.iou(pd.bbox) > 0.05
                            or wd.bbox.ioa(pd.bbox) >= 0.05
                        )
                        if in_hand:
                            best_p = min(tracked_persons, key=lambda tp: tp.bbox.distance_to(pd.bbox))
                            traj.person_held_frames[best_p.track_id] = traj.person_held_frames.get(best_p.track_id, 0) + 1
                            traj.person_scores[best_p.track_id] = traj.person_scores.get(best_p.track_id, 0.0) + 3.0
                            traj.last_associated_person = best_p.track_id
                            traj.last_held_bbox = wd.bbox
                            traj.last_held_timestamp = b_ts
                            traj.estimated_release_timestamp = b_ts
                            traj.initial_unheld_frames = 0
                            traj.is_pre_existing_litter = False
                            curr_dist = w_curr.bbox.distance_to(best_p.bbox)
                            py1_c, ph_c = best_p.bbox.y1, best_p.bbox.height
                            wy_c = w_curr.bbox.center[1]
                            moved_down = (wy_c - wd.bbox.center[1]) >= 25.0
                            still_held = (py1_c <= wy_c <= py1_c + 0.85 * ph_c) and (not moved_down) and (
                                curr_dist < holding_max_dist * 0.65
                                or w_curr.bbox.iou(best_p.bbox) > 0.03
                                or w_curr.bbox.ioa(best_p.bbox) >= 0.10
                            )
                            traj.release_confirmed = not still_held
                            if traj.release_confirmed and traj.ground_contact_timestamp is None:
                                traj.ground_contact_timestamp = current_ts
                            logger.info(
                                "Retrospective buffer recovery linked %s -> %s at t=%.2f (released=%s)",
                                w_curr.track_id, best_p.track_id, b_ts, traj.release_confirmed,
                            )
                            break

        for _, traj in candidates:
            traj.retrospective_checked = True

    def _process_frame(
        self,
        frame: np.ndarray,
        ts: float,
        f_idx: int,
        callback: Optional[Callable[[np.ndarray, List[TrackedObject], List[TrackedObject], List[ConfirmedLitterEvent]], None]],
    ) -> None:
        t_frame_start = time.perf_counter()
        self.frame_count += 1

        # 1. Person Detection
        person_dets = self.person_detector.detect(frame)
        person_boxes = [d.bbox for d in person_dets]
        # Include recently-seen active person tracks (<= 2 lost frames) so 1-frame flicker
        # does not expose a person's face/body as an unguarded waste candidate.
        if self.tracker and hasattr(self.tracker, "person_tracker"):
            pt = self.tracker.person_tracker
            for tid, tr in getattr(pt, "_active_tracks", {}).items():
                if getattr(pt, "_lost_frames", {}).get(tid, 0) <= 2:
                    if not any(tr.bbox.iou(pb) >= 0.50 for pb in person_boxes):
                        person_boxes.append(tr.bbox)

        # 2. Waste Detection (skip on live empty scenes with 0 persons and 0 active waste tracks)
        has_active_waste = bool(self.tracker and self.tracker.waste_tracker._active_tracks)
        if self.camera and self.camera.is_live and (not person_dets) and (not has_active_waste):
            waste_dets = []
        else:
            waste_dets = self.waste_detector.detect(frame, person_boxes=person_boxes)

        # 3. Multi-Object Tracking
        tracked_persons, tracked_waste = self.tracker.update(person_dets, waste_dets, f_idx, ts)

        # 4. Spatiotemporal Association
        h_f, w_f = frame.shape[:2]
        new_events = self.association_engine.process_frame(
            persons=tracked_persons,
            waste_items=tracked_waste,
            frame_w=w_f,
            frame_h=h_f,
            frame_idx=f_idx,
            timestamp=ts,
        )

        # 4b. Bounded retrospective buffer recovery on live streams for newly-appearing ground waste
        if self.camera and self.camera.is_live and tracked_persons and tracked_waste:
            self._try_retrospective_holding_recovery(tracked_persons, tracked_waste, ts)

        # 5. For each confirmed event: Trigger Face Recognition & Schedule Evidence
        for event in new_events:
            self.total_events += 1
            t_rec_start = time.perf_counter()
            person_box_coords = None
            person_history = []
            if event.person_track_id and self.tracker:
                person_history = self.tracker.get_person_history(event.person_track_id)
                p_obj = next((p for p in tracked_persons if p.track_id == event.person_track_id), None)
                if p_obj:
                    person_box_coords = (p_obj.bbox.x1, p_obj.bbox.y1, p_obj.bbox.x2, p_obj.bbox.y2)

            rel_ts = event.estimated_release_timestamp
            recent_frames = self.camera.buffer.get_window(rel_ts - 2.5, rel_ts + 2.5)
            if not recent_frames:
                recent_frames = self.camera.buffer.get_window(ts - 3.0, ts + 0.5)

            self._ensure_face_adapter_ready()
            id_name, sim, r_stat, face_crop = self.face_adapter.process_event(
                event=event,
                frames=recent_frames,
                person_box=person_box_coords,
                person_history=person_history,
            )
            event.recognized_person = id_name
            event.recognition_status = r_stat
            event.processing_latency_ms = (time.perf_counter() - t_rec_start) * 1000

            self.evidence_recorder.schedule_clip(event, face_crop)

        # 6. Check pending evidence clips whose post-event window has elapsed
        finalized_events = self.evidence_recorder.check_pending(ts)
        for fin_evt in finalized_events:
            self.storage.append_event(fin_evt)

        w_err = getattr(self.waste_detector, "last_error", None) if self.waste_detector else None
        if isinstance(w_err, str) and w_err:
            self._telemetry["waste_inference_errors"] = int(getattr(self.waste_detector, "inference_error_count", 0))
            self._telemetry["last_waste_inference_error"] = w_err

        dt = time.perf_counter() - t_frame_start
        self.inference_latency_ms = dt * 1000.0
        self.processing_fps = 1.0 / dt if dt > 0 else 0.0
        self._maybe_update_telemetry(force=False)
        self._write_diagnostic_record(
            capture_frame_idx=f_idx,
            capture_ts=ts,
            infer_start=t_frame_start,
            infer_end=time.perf_counter(),
            tracked_persons=tracked_persons,
            tracked_waste=tracked_waste,
            new_events=new_events,
            finalized_events=finalized_events,
        )

        if callback:
            callback(frame, tracked_persons, tracked_waste, new_events)

    def _write_diagnostic_record(
        self,
        capture_frame_idx: int,
        capture_ts: float,
        infer_start: float,
        infer_end: float,
        tracked_persons: List[TrackedObject],
        tracked_waste: List[TrackedObject],
        new_events: List[ConfirmedLitterEvent],
        finalized_events: List[ConfirmedLitterEvent],
    ) -> None:
        if self._diagnostic_trace_path is None:
            return
        if self._diagnostic_records_written >= self._diagnostic_max_records:
            return

        import json

        interval_s = (infer_start - self._prev_processed_ts) if self._prev_processed_ts is not None else 0.0
        self._prev_processed_ts = infer_start
        capture_age_s = max(0.0, time.monotonic() - capture_ts) if (self.camera and self.camera.is_live) else 0.0

        waste_details = []
        for w in tracked_waste:
            traj = self.association_engine._track_states.get(w.track_id) if self.association_engine else None
            waste_details.append({
                "track_id": w.track_id,
                "class": w.class_name,
                "conf": round(w.confidence, 3),
                "bbox": [round(v, 1) for v in (w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2)],
                "state": traj.state.value if traj else None,
                "held_frames": dict(traj.person_held_frames) if traj else {},
                "person_scores": {k: round(v, 2) for k, v in traj.person_scores.items()} if traj else {},
                "pre_existing": traj.is_pre_existing_litter if traj else None,
                "initial_unheld": traj.initial_unheld_frames if traj else None,
                "ground_contact_ts": round(traj.ground_contact_timestamp, 3) if (traj and traj.ground_contact_timestamp) else None,
                "stationary_elapsed_s": round(capture_ts - traj.stationary_start_timestamp, 3)
                if (traj and traj.stationary_start_timestamp is not None) else 0.0,
                "is_rolling": traj.is_rolling if traj else None,
                "release_confirmed": traj.release_confirmed if traj else None,
                "rejection_reason": traj.last_rejection_reason if traj else None,
            })

        rec = {
            "processed_frame_idx": self.frame_count,
            "capture_frame_idx": capture_frame_idx,
            "capture_ts": round(capture_ts, 4),
            "infer_start": round(infer_start, 4),
            "infer_end": round(infer_end, 4),
            "capture_to_infer_age_s": round(capture_age_s, 3),
            "interval_since_prev_s": round(interval_s, 3),
            "overwritten_frames": self.camera.overwritten_frames if self.camera else 0,
            "persons": [
                {"track_id": p.track_id, "conf": round(p.confidence, 3), "bbox": [round(v, 1) for v in (p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2)]}
                for p in tracked_persons
            ],
            "waste": waste_details,
            "rejected_waste": list(getattr(self.waste_detector, "last_rejections", []) or []) if self.waste_detector else [],
            "new_events": [e.event_id for e in new_events],
            "persisted_events": [e.event_id for e in finalized_events],
        }
        try:
            with open(self._diagnostic_trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self._diagnostic_records_written += 1
        except Exception as e:
            logger.warning("Failed writing diagnostic record: %s", e)

    def run(
        self,
        max_frames: Optional[int] = None,
        callback: Optional[Callable[[np.ndarray, List[TrackedObject], List[TrackedObject], List[ConfirmedLitterEvent]], None]] = None,
    ) -> None:
        """Execute processing loop over video stream."""
        if not self.camera:
            logger.error("Camera not configured. Aborting run.")
            return
        if not self.camera.is_opened and not self.camera.open():
            self.camera_status = "ERROR"
            self.status = "ERROR"
            logger.error("Camera could not be opened. Aborting run.")
            return

        self.camera_status = "CAMERA_READY"
        self.is_running = True
        self.frame_count = 0
        t_start = time.perf_counter()

        logger.info("Starting processing loop (live=%s, mode=%s)...", self.camera.is_live, self.performance_mode)
        try:
            if self.camera.is_live:
                self.camera.start_async_capture()
                last_processed_idx = -1
                last_infer_ts = 0.0

                while self.is_running:
                    if not self.detectors_ready:
                        if self.model_status == "ERROR":
                            logger.error("Model initialization failed; stopping live run.")
                            break
                        latest = self.camera.get_latest_frame(copy=True)
                        self._maybe_update_telemetry(force=False)
                        if latest is not None and callback is not None:
                            callback(latest[0], [], [], [])
                        time.sleep(0.03)
                        continue

                    if self._min_inference_interval_s > 0.0:
                        elapsed = time.perf_counter() - last_infer_ts
                        if elapsed < self._min_inference_interval_s:
                            latest = self.camera.get_latest_frame(copy=True)
                            self._maybe_update_telemetry(force=False)
                            if latest is not None and callback is not None:
                                callback(latest[0], [], [], [])
                            time.sleep(min(0.03, self._min_inference_interval_s - elapsed))
                            continue

                    item = self.camera.get_next_inference_frame(last_processed_idx, timeout=0.05)
                    if item is None:
                        self._maybe_update_telemetry(force=False)
                        continue

                    frame, ts, f_idx = item
                    last_processed_idx = f_idx
                    last_infer_ts = time.perf_counter()
                    self._process_frame(frame, ts, f_idx, callback)

                    if max_frames and self.frame_count >= max_frames:
                        logger.info("Reached requested max_frames limit (%d)", max_frames)
                        break
            else:
                for frame, ts, f_idx in self.camera.stream():
                    if not self.is_running:
                        break
                    self._process_frame(frame, ts, f_idx, callback)
                    if max_frames and self.frame_count >= max_frames:
                        logger.info("Reached requested max_frames limit (%d)", max_frames)
                        break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self.stop()
            t_total = time.perf_counter() - t_start
            avg_fps = self.frame_count / t_total if t_total > 0 else 0.0
            logger.info("Processing stopped. Processed %d frames in %.2fs (Average FPS: %.2f)", self.frame_count, t_total, avg_fps)

    def stop(self) -> None:
        """Flush evidence, append remaining events, and release camera."""
        self.is_running = False
        if self._model_thread is not None and self._model_thread.is_alive():
            self._model_thread.join(timeout=2.0)

        if self.evidence_recorder and self.storage:
            flushed = self.evidence_recorder.flush_all()
            for evt in flushed:
                self.storage.append_event(evt)

        if self.camera:
            self.camera.close()
