"""
Thread-safe rolling frame buffer for pre- and post-event video evidence capture.

Stores frames JPEG-compressed in memory by default so 12 seconds of 30 FPS
footage consumes ~15-25 MiB instead of ~427 MiB of raw BGR arrays, while
preserving exact timestamps, frame indices, dimensions, and thread-safe
window extraction.
"""

from collections import deque
import threading
from typing import Deque, List, Optional, Tuple, Union

import cv2
import numpy as np

_Payload = Union[bytes, np.ndarray]


class RollingFrameBuffer:
    """Thread-safe rolling buffer of recent video frames with bounded memory."""

    def __init__(
        self,
        max_seconds: float = 12.0,
        assumed_fps: float = 30.0,
        min_frames: int = 10,
        jpeg_quality: int = 85,
        max_bytes: int = 64 * 1024 * 1024,
        compress: bool = True,
    ):
        """Initialize the rolling frame buffer.

        Args:
            max_seconds: Maximum temporal span in seconds.
            assumed_fps: Expected frame rate used to compute max frame count.
            min_frames: Minimum frame capacity to retain.
            jpeg_quality: JPEG encoding quality (1-100) when compress=True.
            max_bytes: Hard memory cap in bytes for stored payloads.
            compress: Whether to store frames as JPEG bytes instead of raw BGR.
        """
        self.max_seconds = max_seconds
        self.assumed_fps = max(1.0, assumed_fps)
        self.min_frames = max(1, int(min_frames))
        self.max_frames = max(self.min_frames, int(self.max_seconds * self.assumed_fps))
        self._jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._compress = bool(compress)

        self._lock = threading.Lock()
        self._buffer: Deque[Tuple[float, _Payload, int]] = deque()
        self._total_bytes: int = 0
        self._dropped_frames: int = 0

    @staticmethod
    def _payload_size(payload: _Payload) -> int:
        if isinstance(payload, (bytes, bytearray)):
            return len(payload)
        return int(payload.nbytes)

    def _encode(self, frame: np.ndarray) -> _Payload:
        if self._compress:
            ok, encoded = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
            )
            if ok:
                return encoded.tobytes()
        return frame.copy()

    @staticmethod
    def _decode(payload: _Payload) -> Optional[np.ndarray]:
        if isinstance(payload, (bytes, bytearray)):
            arr = np.frombuffer(payload, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return payload.copy()

    def append(self, timestamp: float, frame: np.ndarray, frame_idx: int) -> None:
        """Append a frame (encoded outside the lock) and enforce frame/byte bounds."""
        if frame is None:
            return
        payload = self._encode(frame)
        size = self._payload_size(payload)

        with self._lock:
            self._buffer.append((timestamp, payload, frame_idx))
            self._total_bytes += size

            while len(self._buffer) > self.max_frames:
                _, evicted, _ = self._buffer.popleft()
                self._total_bytes -= self._payload_size(evicted)

            while self._total_bytes > self._max_bytes and len(self._buffer) > self.min_frames:
                _, evicted, _ = self._buffer.popleft()
                self._total_bytes -= self._payload_size(evicted)
                self._dropped_frames += 1

    def get_window(self, start_ts: float, end_ts: float) -> List[Tuple[float, np.ndarray, int]]:
        """Retrieve and decode all frames within [start_ts, end_ts]."""
        with self._lock:
            snapshot = [
                (ts, payload, idx)
                for ts, payload, idx in self._buffer
                if start_ts <= ts <= end_ts
            ]

        result: List[Tuple[float, np.ndarray, int]] = []
        for ts, payload, idx in snapshot:
            decoded = self._decode(payload)
            if decoded is not None:
                result.append((ts, decoded, idx))
        return result

    def get_latest_frame(self) -> Optional[Tuple[float, np.ndarray, int]]:
        """Return and decode the most recent frame in the buffer."""
        with self._lock:
            if not self._buffer:
                return None
            ts, payload, idx = self._buffer[-1]

        decoded = self._decode(payload)
        if decoded is None:
            return None
        return (ts, decoded, idx)

    @property
    def memory_bytes(self) -> int:
        """Current in-memory payload size in bytes."""
        with self._lock:
            return self._total_bytes

    @property
    def memory_mb(self) -> float:
        """Current in-memory payload size in MiB."""
        return self.memory_bytes / (1024.0 * 1024.0)

    @property
    def dropped_frames(self) -> int:
        """Number of frames evicted early due to the byte budget."""
        with self._lock:
            return self._dropped_frames

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._total_bytes = 0
