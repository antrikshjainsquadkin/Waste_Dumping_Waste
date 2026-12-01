"""Shared Camera Capture Service providing a single source for detection and recording."""

from __future__ import annotations

from collections import deque
import logging
import math
import os
import re
import threading
import time
from typing import Deque, Generator, Optional, Tuple
import cv2
import numpy as np

from app.capture.frame_buffer import RollingFrameBuffer

logger = logging.getLogger(__name__)


class SharedCameraService:
    """Provides video stream capture with an integrated rolling buffer.

    For live sources (webcam or RTSP/HTTP), supports a dedicated background
    capture thread that owns ``cv2.VideoCapture``, continuously populates the
    compressed ``RollingFrameBuffer``, and maintains a single-slot latest-frame
    handoff so preview and inference never block on stale queued frames.
    For prerecorded video files, ``stream()`` remains synchronous and
    deterministic with presentation-time timestamps.
    """

    def __init__(
        self,
        source: str | int = 0,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        buffer_duration_seconds: float = 12.0,
        jpeg_quality: int = 85,
        max_buffer_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self.source = source
        self.target_width = width
        self.target_height = height
        self.target_fps = fps
        self.buffer = RollingFrameBuffer(
            max_seconds=buffer_duration_seconds,
            assumed_fps=fps,
            jpeg_quality=jpeg_quality,
            max_bytes=max_buffer_bytes,
        )

        self._cap: Optional[cv2.VideoCapture] = None
        self._is_opened = False
        self._frame_count = 0
        self._is_video_file = False
        self._fps_actual = float(fps)
        self._stream_start_ts = 0.0

        # Async live-capture state
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._latest_lock = threading.Lock()
        self._latest_cond = threading.Condition(self._latest_lock)
        self._latest_slot: Optional[Tuple[np.ndarray, float, int]] = None
        self._last_consumed_idx: int = -1
        self._overwritten_frames: int = 0
        self._capture_timestamps: Deque[float] = deque(maxlen=30)
        self._capture_fps: float = 0.0
        self._capture_error: Optional[str] = None
        self._reconnect_count: int = 0
        self._last_frame_ts: float = 0.0

    @staticmethod
    def mask_source(source: str | int) -> str:
        """Mask embedded credentials in RTSP/HTTP URLs before logging."""
        text = str(source)
        return re.sub(r"://([^:/@\s]+):([^@/\s]+)@", r"://\1:***@", text)

    @staticmethod
    def is_video_file_source(source: str | int) -> bool:
        """Return True when ``source`` points to an existing local video file."""
        return isinstance(source, str) and (not source.isdigit()) and os.path.isfile(source)

    @staticmethod
    def is_network_stream_source(source: str | int) -> bool:
        """Return True when ``source`` is an RTSP/HTTP(S) network stream URL."""
        return isinstance(source, str) and source.strip().lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))

    def _create_capture(self, src: str | int) -> cv2.VideoCapture:
        if isinstance(src, int) and os.name == "nt":
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
            return cap
        if self.is_network_stream_source(src) and hasattr(cv2, "CAP_FFMPEG"):
            params = []
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000])
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            try:
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
                if cap is not None and cap.isOpened():
                    return cap
                if cap is not None:
                    cap.release()
                return cap
            except TypeError:
                pass
        return cv2.VideoCapture(src)

    def open(self) -> bool:
        """Open camera stream or video file."""
        src = self.source
        if isinstance(src, str):
            if src.isdigit():
                src = int(src)
            elif os.path.isfile(src):
                self._is_video_file = True

        safe_src = self.mask_source(src)
        logger.info("Opening SharedCameraService with source: %s", safe_src)
        self._cap = self._create_capture(src)

        if not self._cap or not self._cap.isOpened():
            logger.error("Failed to open video source: %s", self.mask_source(self.source))
            self._is_opened = False
            return False

        if not self._is_video_file:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        else:
            file_fps = self._cap.get(cv2.CAP_PROP_FPS)
            if file_fps and math.isfinite(file_fps) and 1.0 <= file_fps <= 240.0:
                self._fps_actual = float(file_fps)

        self._is_opened = True
        self._frame_count = 0
        self._stream_start_ts = time.monotonic()
        self._last_frame_ts = 0.0
        self._capture_error = None
        logger.info("SharedCameraService opened successfully (FPS: %.2f)", self._fps_actual)
        return True

    @property
    def fps(self) -> float:
        return self._fps_actual

    @property
    def is_opened(self) -> bool:
        return self._is_opened and self._cap is not None and self._cap.isOpened()

    @property
    def is_live(self) -> bool:
        return not self._is_video_file

    @property
    def is_capturing(self) -> bool:
        return self._capture_thread is not None and self._capture_thread.is_alive()

    @property
    def capture_fps(self) -> float:
        with self._latest_lock:
            return self._capture_fps

    @property
    def overwritten_frames(self) -> int:
        with self._latest_lock:
            return self._overwritten_frames

    @property
    def capture_error(self) -> Optional[str]:
        with self._latest_lock:
            return self._capture_error

    @property
    def reconnect_count(self) -> int:
        with self._latest_lock:
            return self._reconnect_count

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float, int]:
        """Read single frame, append to buffer, return (success, frame, timestamp, frame_idx)."""
        if not self.is_opened or self._cap is None:
            return False, None, 0.0, -1

        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            return False, None, 0.0, -1

        self._frame_count += 1
        if self._is_video_file and self._fps_actual > 0:
            ts = self._stream_start_ts + (self._frame_count - 1) / self._fps_actual
        else:
            ts = time.monotonic()

        if self._last_frame_ts > 0.0 and ts <= self._last_frame_ts:
            ts = self._last_frame_ts + 1e-6
        self._last_frame_ts = ts

        self.buffer.append(ts, frame, self._frame_count)
        return True, frame, ts, self._frame_count

    def start_async_capture(self) -> bool:
        """Start background capture thread for live sources (no-op for video files)."""
        if self._is_video_file:
            return False
        if not self.is_opened:
            return False
        if self.is_capturing:
            return True

        self._stop_event.clear()
        with self._latest_lock:
            self._latest_slot = None
            self._last_consumed_idx = -1
            self._overwritten_frames = 0
            self._capture_timestamps.clear()
            self._capture_fps = 0.0
            self._capture_error = None

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="SharedCameraCaptureWorker",
            daemon=True,
        )
        self._capture_thread.start()
        return True

    def _attempt_reconnect(self) -> bool:
        """Release and reopen live capture without resetting monotonic frame/time state."""
        src = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        new_cap = self._create_capture(src)
        if not new_cap or not new_cap.isOpened():
            self._cap = new_cap
            self._is_opened = False
            return False
        new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        new_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        new_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
        new_cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap = new_cap
        self._is_opened = True
        with self._latest_lock:
            self._reconnect_count += 1
            self._capture_error = None
        logger.info("Live source reconnected successfully: %s", self.mask_source(self.source))
        return True

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        failed_reconnects = 0
        while not self._stop_event.is_set():
            ok, frame, ts, idx = self.read_frame()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 50 and consecutive_failures % 50 == 0:
                    safe_src = self.mask_source(self.source)
                    msg = f"Live capture failed to read {consecutive_failures} consecutive frames from {safe_src}"
                    logger.warning(msg)
                    with self._latest_lock:
                        self._capture_error = msg
                        self._latest_slot = None
                    if not self._is_video_file:
                        if self._attempt_reconnect():
                            failed_reconnects = 0
                        else:
                            failed_reconnects += 1
                            time.sleep(min(2.0, 0.25 * min(8, failed_reconnects)))
                time.sleep(0.02)
                continue

            consecutive_failures = 0
            failed_reconnects = 0
            with self._latest_cond:
                if (
                    self._latest_slot is not None
                    and self._latest_slot[2] > self._last_consumed_idx
                ):
                    self._overwritten_frames += 1

                self._latest_slot = (frame, ts, idx)
                self._capture_timestamps.append(ts)
                if len(self._capture_timestamps) >= 2:
                    span = self._capture_timestamps[-1] - self._capture_timestamps[0]
                    if span > 0:
                        self._capture_fps = (len(self._capture_timestamps) - 1) / span
                self._capture_error = None
                self._latest_cond.notify_all()

    def get_latest_frame(self, copy: bool = True) -> Optional[Tuple[np.ndarray, float, int]]:
        """Non-blocking read of the newest captured live frame (for preview)."""
        with self._latest_lock:
            if self._latest_slot is None:
                return None
            frame, ts, idx = self._latest_slot
            return (frame.copy() if copy else frame, ts, idx)

    def get_next_inference_frame(
        self,
        last_processed_idx: int,
        timeout: float = 0.05,
    ) -> Optional[Tuple[np.ndarray, float, int]]:
        """Wait up to ``timeout`` for a live frame newer than ``last_processed_idx``."""
        with self._latest_cond:
            if self._latest_slot is None or self._latest_slot[2] <= last_processed_idx:
                self._latest_cond.wait(timeout=timeout)
            if self._stop_event.is_set() or self._latest_slot is None:
                return None
            frame, ts, idx = self._latest_slot
            if idx <= last_processed_idx:
                return None
            self._last_consumed_idx = idx
            return (frame.copy(), ts, idx)

    def stop_async_capture(self, timeout: float = 2.0) -> None:
        """Signal the background capture thread to stop and wait for exit."""
        self._stop_event.set()
        with self._latest_cond:
            self._latest_cond.notify_all()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=timeout)
        self._capture_thread = None

    def stream(self) -> Generator[Tuple[np.ndarray, float, int], None, None]:
        """Yield frames continuously until stream ends (deterministic for video files)."""
        while self.is_opened:
            ok, frame, ts, idx = self.read_frame()
            if not ok or frame is None:
                break
            yield frame, ts, idx

    def close(self) -> None:
        """Stop async capture (if running) and release underlying capture resource."""
        self.stop_async_capture()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as e:
                logger.warning("Error releasing cv2.VideoCapture: %s", e)
            self._cap = None
        self._is_opened = False
        logger.info("SharedCameraService closed.")
