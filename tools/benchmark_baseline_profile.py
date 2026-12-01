"""Baseline Performance and Accuracy Benchmark for Waste Dumping Detection System V2.

Measures loading time, component latency breakdown (person, waste, tracking, association),
total per-frame latency, FPS, CPU utilization, and RAM usage under controlled conditions.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

# Add project root
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import psutil
import torch

from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.tracking.tracker import MultiObjectTrackingService

BENCHMARK_OUTPUT_DIR = REPO_ROOT / "validation" / "benchmark_run"
BENCHMARK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"
SAMPLE_IMG_PATH = REPO_ROOT / "validation" / "real_world_test_8class" / "run_02" / "webcam_raw.jpg"
SAMPLE_VIDEO_PATH = REPO_ROOT / "data" / "test_clip.mp4"


def profile_baseline(num_frames: int = 30, warm_up: int = 5):
    process = psutil.Process(os.getpid())
    gc.collect()
    ram_initial_mb = process.memory_info().rss / 1024 / 1024

    print("=" * 70)
    print(" BASELINE PERFORMANCE & ACCURACY PROBE (3-CLASS TRUSTED MODEL)")
    print("=" * 70)
    print(f"PyTorch Version: {torch.__version__}")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"PyTorch Thread Count: {torch.get_num_threads()}")
    print(f"Waste Checkpoint: {MODEL_WASTE_PATH} ({MODEL_WASTE_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Person Checkpoint: {MODEL_PERSON_PATH} ({MODEL_PERSON_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Initial Process RAM: {ram_initial_mb:.2f} MB")

    # 1. Measure Model Loading Latency
    t0 = time.perf_counter()
    person_detector = PersonDetector(
        model_path=MODEL_PERSON_PATH,
        confidence_threshold=0.35,
        image_size=416,
        device="cpu",
    )
    t_load_person = time.perf_counter() - t0

    t0 = time.perf_counter()
    waste_detector = WasteDetector(
        model_path=MODEL_WASTE_PATH,
        confidence_threshold=0.25,
        image_size=416,
        device="cpu",
        verify_sha256=True,
    )
    t_load_waste = time.perf_counter() - t0

    print(f"\n[MODEL LOADING]")
    print(f"  Person Detector Load Time: {t_load_person:.3f} s")
    print(f"  Waste Detector Load Time:  {t_load_waste:.3f} s")
    print(f"  Combined Model Load Time:  {t_load_person + t_load_waste:.3f} s")

    # 2. Accuracy on Positive Sample (webcam_raw.jpg)
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    if img is None:
        raise FileNotFoundError(f"Missing sample image at {SAMPLE_IMG_PATH}")

    # Baseline Detection on webcam_raw.jpg
    p_dets = person_detector.detect(img)
    w_dets = waste_detector.detect(img, person_boxes=[p.bbox for p in p_dets])

    accuracy_sample = {
        "person_detected_count": len(p_dets),
        "person_boxes": [{"conf": p.confidence, "box": (p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2)} for p in p_dets],
        "waste_detected_count": len(w_dets),
        "waste_boxes": [{"class": w.class_name, "conf": w.confidence, "box": (w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2), "area": w.bbox.area} for w in w_dets],
    }
    print(f"\n[ACCURACY CHECK ON POSITIVE WEBCAM SAMPLE]")
    print(f"  Person count: {len(p_dets)}")
    for p in p_dets:
        print(f"    Person conf={p.confidence:.4f}, box=({p.bbox.x1:.1f}, {p.bbox.y1:.1f}, {p.bbox.x2:.1f}, {p.bbox.y2:.1f})")
    print(f"  Waste count:  {len(w_dets)}")
    for w in w_dets:
        print(f"    Waste class='{w.class_name}', conf={w.confidence:.4f}, box=({w.bbox.x1:.1f}, {w.bbox.y1:.1f}, {w.bbox.x2:.1f}, {w.bbox.y2:.1f}), area={w.bbox.area:.1f}")

    # 3. Component Latency Breakdown Benchmarking
    tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
    zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
    assoc_engine = PersonWasteAssociationEngine(zone_manager=zones)

    # Warmup
    print(f"\n[RUNNING {warm_up} WARM-UP INFERENCES]...")
    for _ in range(warm_up):
        p_temp = person_detector.detect(img)
        _ = waste_detector.detect(img, person_boxes=[p.bbox for p in p_temp])

    # Benchmarking repetitions
    print(f"[MEASURING {num_frames} STEADY-STATE CYCLES]...")
    lat_person = []
    lat_waste = []
    lat_tracking = []
    lat_assoc = []
    lat_total = []
    cpu_samples = []

    psutil.cpu_percent(interval=None)  # prime cpu measure

    for i in range(num_frames):
        t_cycle_start = time.perf_counter()

        # Step A: Person Detection
        t0 = time.perf_counter()
        p_candidates = person_detector.detect(img)
        t_p = (time.perf_counter() - t0) * 1000
        lat_person.append(t_p)

        # Step B: Waste Detection
        p_boxes = [p.bbox for p in p_candidates]
        t0 = time.perf_counter()
        w_candidates = waste_detector.detect(img, person_boxes=p_boxes)
        t_w = (time.perf_counter() - t0) * 1000
        lat_waste.append(t_w)

        # Step C: Tracking
        t0 = time.perf_counter()
        tr_p, tr_w = tracker.update(p_candidates, w_candidates, i + 1, (i + 1) * 0.033)
        t_t = (time.perf_counter() - t0) * 1000
        lat_tracking.append(t_t)

        # Step D: Association
        t0 = time.perf_counter()
        h_f, w_f = img.shape[:2]
        _ = assoc_engine.process_frame(tr_p, tr_w, w_f, h_f, i + 1, (i + 1) * 0.033)
        t_a = (time.perf_counter() - t0) * 1000
        lat_assoc.append(t_a)

        t_total = (time.perf_counter() - t_cycle_start) * 1000
        lat_total.append(t_total)

        if (i + 1) % 5 == 0:
            cpu_samples.append(psutil.cpu_percent(interval=None))

    ram_final_mb = process.memory_info().rss / 1024 / 1024
    ram_delta_mb = ram_final_mb - ram_initial_mb

    def calc_stats(arr):
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
        }

    stats_person = calc_stats(lat_person)
    stats_waste = calc_stats(lat_waste)
    stats_tracking = calc_stats(lat_tracking)
    stats_assoc = calc_stats(lat_assoc)
    stats_total = calc_stats(lat_total)

    avg_fps = 1000.0 / stats_total["mean"] if stats_total["mean"] > 0 else 0.0
    mean_cpu = float(np.mean(cpu_samples)) if cpu_samples else 0.0

    print("\n" + "=" * 70)
    print(" BASELINE BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    print(f"Person Inference Latency:   Mean: {stats_person['mean']:.2f} ms | p95: {stats_person['p95']:.2f} ms")
    print(f"Waste Inference Latency:    Mean: {stats_waste['mean']:.2f} ms | p95: {stats_waste['p95']:.2f} ms")
    print(f"Tracking Latency:           Mean: {stats_tracking['mean']:.3f} ms | p95: {stats_tracking['p95']:.3f} ms")
    print(f"Association Latency:        Mean: {stats_assoc['mean']:.3f} ms | p95: {stats_assoc['p95']:.3f} ms")
    print(f"Total Per-Frame Latency:    Mean: {stats_total['mean']:.2f} ms | p95: {stats_total['p95']:.2f} ms")
    print(f"Sustained Processing FPS:   {avg_fps:.2f} FPS")
    print(f"CPU Utilization:            {mean_cpu:.1f}%")
    print(f"RAM Usage:                  Initial: {ram_initial_mb:.1f} MB -> Final: {ram_final_mb:.1f} MB (Delta: +{ram_delta_mb:.1f} MB)")
    print(f"Waste Model File Size:      {MODEL_WASTE_PATH.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"Person Model File Size:     {MODEL_PERSON_PATH.stat().st_size / 1024 / 1024:.2f} MB")
    print("=" * 70)

    results_data = {
        "hardware": {
            "cpu": "Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz",
            "cores": 2,
            "logical_processors": 4,
            "threads_configured": torch.get_num_threads(),
        },
        "model_files": {
            "waste_model": str(MODEL_WASTE_PATH),
            "waste_size_mb": MODEL_WASTE_PATH.stat().st_size / 1024 / 1024,
            "person_model": str(MODEL_PERSON_PATH),
            "person_size_mb": MODEL_PERSON_PATH.stat().st_size / 1024 / 1024,
        },
        "loading_times_s": {
            "person_detector": t_load_person,
            "waste_detector": t_load_waste,
            "combined": t_load_person + t_load_waste,
        },
        "latencies_ms": {
            "person": stats_person,
            "waste": stats_waste,
            "tracking": stats_tracking,
            "association": stats_assoc,
            "total_frame": stats_total,
        },
        "sustained_fps": avg_fps,
        "cpu_percent": mean_cpu,
        "ram_mb": {
            "initial": ram_initial_mb,
            "final": ram_final_mb,
            "delta": ram_delta_mb,
        },
        "accuracy_sample": accuracy_sample,
    }

    out_json = BENCHMARK_OUTPUT_DIR / "baseline_benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    print(f"Saved benchmark results to: {out_json}")
    return results_data


if __name__ == "__main__":
    profile_baseline(num_frames=20, warm_up=3)
