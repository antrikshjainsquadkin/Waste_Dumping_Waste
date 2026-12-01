"""Comprehensive CPU Benchmark for Run 04.

Measures latency (mean, median, p95), throughput (FPS), and memory footprint
for waste detector (416 vs 640), person detector, tracking, and spatiotemporal association.
Saves results to validation/real_world_test_8class/run_04/cpu_benchmark_results.json.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.tracking.tracker import MultiObjectTrackingService

RUN_04_DIR = PROJECT_ROOT / "validation" / "real_world_test_8class" / "run_04"
RUN_04_DIR.mkdir(parents=True, exist_ok=True)

MODEL_8CLASS_PATH = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m_8class.pt"
MODEL_3CLASS_PATH = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = PROJECT_ROOT / "models" / "person" / "person_detector.pt"
ZONES_PATH = PROJECT_ROOT / "config" / "zones.yaml"
WEBCAM_IMG_PATH = RUN_04_DIR / "webcam_raw.jpg"


def run_benchmark():
    process = psutil.Process(os.getpid())
    ram_initial_mb = process.memory_info().rss / (1024 * 1024)
    vmem = psutil.virtual_memory()

    benchmark_data = {
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "python_version": platform.python_version(),
            "cpu_architecture": platform.machine(),
            "cpu_logical_cores": os.cpu_count(),
            "total_ram_gb": round(vmem.total / (1024**3), 2),
            "available_ram_gb": round(vmem.available / (1024**3), 2),
            "pytorch_version": torch.__version__,
        },
        "configs_evaluated": {},
    }

    test_img = cv2.imread(str(WEBCAM_IMG_PATH))
    assert test_img is not None, "Failed to load test image"
    h, w = test_img.shape[:2]

    # Benchmark across thread configurations
    for n_threads in [1, 2, 4]:
        torch.set_num_threads(n_threads)
        cfg_key = f"threads_{n_threads}"
        benchmark_data["configs_evaluated"][cfg_key] = {}

        # 1. Person Detector @ 416
        p_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
        # Warmup
        _ = p_detector.detect(test_img)
        _ = p_detector.detect(test_img)

        p_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            p_dets = p_detector.detect(test_img)
            p_times.append((time.perf_counter() - t0) * 1000)

        del p_detector
        gc.collect()

        # 2. Waste Detector @ 416
        w_detector_416 = WasteDetector(MODEL_8CLASS_PATH, confidence_threshold=0.25, image_size=416, device="cpu")
        _ = w_detector_416.detect(test_img)
        w416_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = w_detector_416.detect(test_img, person_boxes=[d.bbox for d in p_dets])
            w416_times.append((time.perf_counter() - t0) * 1000)

        del w_detector_416
        gc.collect()

        # 3. Waste Detector @ 640
        w_detector_640 = WasteDetector(MODEL_8CLASS_PATH, confidence_threshold=0.25, image_size=640, device="cpu")
        _ = w_detector_640.detect(test_img)
        w640_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = w_detector_640.detect(test_img, person_boxes=[d.bbox for d in p_dets])
            w640_times.append((time.perf_counter() - t0) * 1000)

        del w_detector_640
        gc.collect()

        # 4. Tracking and Association latency
        tracker = MultiObjectTrackingService()
        zones = ZoneManager(ZONES_PATH)
        assoc = PersonWasteAssociationEngine(zone_manager=zones)

        track_times = []
        assoc_times = []
        for idx in range(10):
            t0 = time.perf_counter()
            tr_p, tr_w = tracker.update(p_dets, [], idx, time.time())
            track_times.append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            _ = assoc.process_frame(tr_p, tr_w, w, h, idx, time.time())
            assoc_times.append((time.perf_counter() - t0) * 1000)

        def stats(arr):
            return {
                "mean_ms": round(float(np.mean(arr)), 2),
                "median_ms": round(float(np.median(arr)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(np.min(arr)), 2),
                "max_ms": round(float(np.max(arr)), 2),
            }

        p_stats = stats(p_times)
        w416_stats = stats(w416_times)
        w640_stats = stats(w640_times)
        tr_stats = stats(track_times)
        as_stats = stats(assoc_times)

        tot_416_mean = p_stats["mean_ms"] + w416_stats["mean_ms"] + tr_stats["mean_ms"] + as_stats["mean_ms"]
        fps_416 = round(1000.0 / tot_416_mean, 2) if tot_416_mean > 0 else 0.0

        tot_640_mean = p_stats["mean_ms"] + w640_stats["mean_ms"] + tr_stats["mean_ms"] + as_stats["mean_ms"]
        fps_640 = round(1000.0 / tot_640_mean, 2) if tot_640_mean > 0 else 0.0

        benchmark_data["configs_evaluated"][cfg_key] = {
            "person_yolo11n_416": p_stats,
            "waste_yolo11m_416": w416_stats,
            "waste_yolo11m_640": w640_stats,
            "bytetrack_tracking": tr_stats,
            "association_engine": as_stats,
            "total_pipeline_416_mean_ms": round(tot_416_mean, 2),
            "estimated_fps_416": fps_416,
            "total_pipeline_640_mean_ms": round(tot_640_mean, 2),
            "estimated_fps_640": fps_640,
        }

    ram_final_mb = process.memory_info().rss / (1024 * 1024)
    benchmark_data["memory_footprint_mb"] = {
        "initial_mb": round(ram_initial_mb, 2),
        "final_mb": round(ram_final_mb, 2),
        "delta_mb": round(ram_final_mb - ram_initial_mb, 2),
    }

    out_file = RUN_04_DIR / "cpu_benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(benchmark_data, f, indent=2)
    print(f"[BENCHMARK] Complete. Wrote results to {out_file}")


if __name__ == "__main__":
    run_benchmark()
