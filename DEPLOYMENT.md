# Waste_dumping_v2 — Local CPU-Only Windows Deployment Guide

## 1. Scope & Product Event Boundary
This deployment supports **OPEN_GROUND_LITTERING** detection only (`association.emit_bin_disposal: false` enforced at startup).
Bin-disposal events are disabled by configuration preflight.

## 2. Verified Target Environment
- **OS:** Windows 11 (`Windows-11-10.0.22621-SP0`)
- **CPU:** Intel Core i5-6300U @ 2.40GHz (2 physical cores / 4 logical processors, CPU-only; no CUDA)
- **Memory:** 7.152 GiB (8 GB class system RAM)
- **Python / Runtime:** Python 3.14.7, PyTorch `2.14.1+cpu`, Ultralytics `8.4.184`, OpenCV `5.0.0`, InsightFace `2.1`, ONNX Runtime (`CPUExecutionProvider`)

## 3. Active Models & Integrity
- **Person Detector:** `models/person/person_detector.pt`
- **Waste Detector (3-class YOLO11m):** `models/waste/waste_detection_yolo11m.pt`
  - Expected SHA-256: `9f2d19a7ce386c6dbb95a725e6197f7b6fb699cd601bbeca9407034396f2ad6a`
  - Confidence thresholds: Waste `0.25`, Person `0.35`, image size `416`

## 4. Runtime Performance Modes (`config/settings.yaml`)
Configure `system.performance_mode`:
- **`balanced` (Default):**
  - `num_threads: 2`, `interop_threads: 1`, `min_inference_interval_s: 0.0`, JPEG buffer quality `85`, buffer cap `64 MiB`.
  - Measured on i5-6300U (`480x864` CCTV video): `1.803 FPS` (`431.4 ms` p50, `530.2 ms` p95), `~648.3 MiB` RSS.
- **`low_cpu`:**
  - `num_threads: 1`, `interop_threads: 1`, `low_cpu_min_interval_seconds: 0.20`, JPEG buffer quality `80`, buffer cap `48 MiB`.
  - Reduces live inference frequency and background CPU load on thermal- or RAM-constrained hosts (`1.458 FPS` on continuous video, `646.2 MiB` RSS).
- **`responsive`:**
  - `num_threads: 2`, `interop_threads: 1`, immediate latest-frame consumption (`min_inference_interval_s: 0.0`), JPEG buffer quality `85`.

## 5. Camera-First Startup & Compressed Rolling Buffer
- **Live Camera / RTSP:** Opens `cv2.VideoCapture` first (`CAMERA_CONNECTING` -> `CAMERA_READY`), starts a dedicated background capture worker that owns `VideoCapture`, and renders live preview immediately while YOLO/InsightFace models load asynchronously (`MODELS_LOADING` -> `DETECTOR_READY`).
- **Latest-Frame Handoff:** Live inference consumes the newest captured frame ID (`get_next_inference_frame`) and never queues stale frames or re-processes the same frame ID.
- **Prerecorded Video Files:** Processed synchronously and deterministically with presentation-time timestamps (`0` dropped frames).
- **Compressed `RollingFrameBuffer`:** Stores frames as in-memory JPEG bytes (`buffer_jpeg_quality: 85`, `buffer_max_bytes: 67108864`). On 360 frames (12s @ 30 FPS) of `480x864` CCTV footage, memory drops from **427.15 MiB** (raw BGR) to **24.18 MiB** (**94.34% reduction**) while preserving full 5s pre-event + 5s post-event MP4 evidence.

## 6. Operator Commands
- **Interactive Menu:** `python main.py --menu`
- **Live Webcam / RTSP with Preview:** `python main.py --source 0`
- **Headless Video File Processing:** `python main.py --source path/to/video.mp4 --no-preview`
- **Run Automated Tests:** `python -m unittest discover -s tests`

## 7. Known Hardware Constraints
- On a 2-core CPU-only laptop (`i5-6300U`), YOLO11m + YOLO11n inference runs at **~1.5–1.8 FPS** (`~430–500 ms` median per frame), NOT 30 FPS real-time. Live camera capture remains decoupled so preview stays smooth and events use the 12s compressed rolling buffer.
- Close heavy background browsers/IDEs before long runs on 8 GB hosts; `ApplicationCoordinator` logs a warning when system memory usage reaches `high_memory_warning_percent` (`92.0%`).
