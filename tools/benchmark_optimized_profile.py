"""Optimized Performance and Accuracy Benchmark for Waste Dumping Detection System V2.

Measures loading time, component latency breakdown (person, waste, tracking, association),
total per-frame latency, FPS, CPU utilization, and RAM usage under the optimized configuration.
Directly compares with baseline results.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import psutil
import torch
import yaml

from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.tracking.tracker import MultiObjectTrackingService

BENCHMARK_OUTPUT_DIR = REPO_ROOT / "validation" / "benchmark_run"
BENCHMARK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_RESULTS_PATH = BENCHMARK_OUTPUT_DIR / "baseline_benchmark_results.json"
OPTIMIZED_RESULTS_PATH = BENCHMARK_OUTPUT_DIR / "optimized_benchmark_results.json"

MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"
SAMPLE_IMG_PATH = REPO_ROOT / "validation" / "real_world_test_8class" / "run_02" / "webcam_raw.jpg"
SAMPLE_VIDEO_PATH = REPO_ROOT / "data" / "test_clip.mp4"


def profile_optimized(num_frames: int = 30, warm_up: int = 5):
    # Load config
    settings_path = REPO_ROOT / "config" / "settings.yaml"
    with open(settings_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    configured_threads = cfg.get("system", {}).get("num_threads", 2)
    torch.set_num_threads(int(configured_threads))
    cv2.setNumThreads(1)

    process = psutil.Process(os.getpid())
    gc.collect()
    ram_initial_mb = process.memory_info().rss / 1024 / 1024

    print("=" * 75)
    print(" OPTIMIZED PERFORMANCE & ACCURACY PROBE (3-CLASS TRUSTED MODEL)")
    print("=" * 75)
    print(f"PyTorch Version:         {torch.__version__}")
    print(f"OpenCV Version:          {cv2.__version__}")
    print(f"PyTorch Thread Count:    {torch.get_num_threads()} (Hardware: 2 physical cores, 4 threads)")
    print(f"cv2 Thread Count:        {cv2.getNumThreads()}")
    print(f"Waste Checkpoint:        {MODEL_WASTE_PATH} ({MODEL_WASTE_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Person Checkpoint:       {MODEL_PERSON_PATH} ({MODEL_PERSON_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Initial Process RAM:     {ram_initial_mb:.2f} MB")

    # 1. Model Loading Latency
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

    # 2. Accuracy Check on Positive Sample
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    if img is None:
        raise FileNotFoundError(f"Missing sample image at {SAMPLE_IMG_PATH}")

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

    # 3. Latency Breakdown Benchmarking
    tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
    zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
    assoc_engine = PersonWasteAssociationEngine(zone_manager=zones)

    print(f"\n[RUNNING {warm_up} WARM-UP INFERENCES]...")
    for _ in range(warm_up):
        p_temp = person_detector.detect(img)
        _ = waste_detector.detect(img, person_boxes=[p.bbox for p in p_temp])

    print(f"[MEASURING {num_frames} STEADY-STATE CYCLES]...")
    lat_person = []
    lat_waste = []
    lat_tracking = []
    lat_assoc = []
    lat_total = []
    cpu_samples = []

    for f_idx in range(num_frames):
        ts = time.time()
        t_frame_start = time.perf_counter()

        # Step 1: Person Detection
        t0 = time.perf_counter()
        p_res = person_detector.detect(img)
        dt_person = (time.perf_counter() - t0) * 1000
        lat_person.append(dt_person)

        # Step 2: Waste Detection
        t0 = time.perf_counter()
        w_res = waste_detector.detect(img, person_boxes=[p.bbox for p in p_res])
        dt_waste = (time.perf_counter() - t0) * 1000
        lat_waste.append(dt_waste)

        # Step 3: Tracking
        t0 = time.perf_counter()
        tr_persons, tr_waste = tracker.update(p_res, w_res, f_idx, ts)
        dt_track = (time.perf_counter() - t0) * 1000
        lat_tracking.append(dt_track)

        # Step 4: Association
        t0 = time.perf_counter()
        events = assoc_engine.process_frame(tr_persons, tr_waste, img.shape[1], img.shape[0], f_idx, ts)
        dt_assoc = (time.perf_counter() - t0) * 1000
        lat_assoc.append(dt_assoc)

        # Total
        dt_total = (time.perf_counter() - t_frame_start) * 1000
        lat_total.append(dt_total)

        if f_idx % 5 == 0:
            cpu_samples.append(psutil.cpu_percent(interval=None))

    ram_final_mb = process.memory_info().rss / 1024 / 1024
    ram_delta_mb = ram_final_mb - ram_initial_mb

    def stats(arr):
        return {
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "median_ms": float(np.median(arr)),
            "p90_ms": float(np.percentile(arr, 90)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(np.min(arr)),
            "max_ms": float(np.max(arr)),
        }

    person_stats = stats(lat_person)
    waste_stats = stats(lat_waste)
    tracking_stats = stats(lat_tracking)
    assoc_stats = stats(lat_assoc)
    total_stats = stats(lat_total)
    sustained_fps = 1000.0 / total_stats["mean_ms"]

    print(f"\n[OPTIMIZED LATENCY BREAKDOWN (ms)]")
    print(f"  Person Detection (YOLO11n): Mean {person_stats['mean_ms']:.2f} ms | p95 {person_stats['p95_ms']:.2f} ms | Min {person_stats['min_ms']:.2f} ms")
    print(f"  Waste Detection  (YOLO11m): Mean {waste_stats['mean_ms']:.2f} ms | p95 {waste_stats['p95_ms']:.2f} ms | Min {waste_stats['min_ms']:.2f} ms")
    print(f"  Multi-Object Tracking:      Mean {tracking_stats['mean_ms']:.2f} ms | p95 {tracking_stats['p95_ms']:.2f} ms")
    print(f"  Spatiotemporal Assoc:       Mean {assoc_stats['mean_ms']:.2f} ms | p95 {assoc_stats['p95_ms']:.2f} ms")
    print(f"  TOTAL PER FRAME:            Mean {total_stats['mean_ms']:.2f} ms | p95 {total_stats['p95_ms']:.2f} ms")
    print(f"  SUSTAINED THROUGHPUT:       {sustained_fps:.2f} FPS")

    print(f"\n[RESOURCE FOOTPRINT]")
    print(f"  Initial RAM: {ram_initial_mb:.2f} MB")
    print(f"  Final RAM:   {ram_final_mb:.2f} MB (Delta: +{ram_delta_mb:.2f} MB)")
    print(f"  CPU Mean:    {float(np.mean(cpu_samples)):.1f}%")

    # Load baseline for direct comparison
    comparison = {}
    if BASELINE_RESULTS_PATH.is_file():
        with open(BASELINE_RESULTS_PATH, "r", encoding="utf-8") as f:
            b_data = json.load(f)
        b_total_mean = b_data["latencies_ms"]["total_frame"]["mean"]
        b_waste_mean = b_data["latencies_ms"]["waste"]["mean"]
        b_person_mean = b_data["latencies_ms"]["person"]["mean"]
        b_fps = b_data["sustained_fps"]

        speedup_total = b_total_mean / total_stats["mean_ms"]
        speedup_waste = b_waste_mean / waste_stats["mean_ms"]
        speedup_person = b_person_mean / person_stats["mean_ms"]
        fps_increase = ((sustained_fps - b_fps) / b_fps) * 100

        comparison = {
            "baseline_total_ms": b_total_mean,
            "optimized_total_ms": total_stats["mean_ms"],
            "total_speedup_x": float(speedup_total),
            "baseline_waste_ms": b_waste_mean,
            "optimized_waste_ms": waste_stats["mean_ms"],
            "waste_speedup_x": float(speedup_waste),
            "baseline_person_ms": b_person_mean,
            "optimized_person_ms": person_stats["mean_ms"],
            "person_speedup_x": float(speedup_person),
            "baseline_fps": b_fps,
            "optimized_fps": sustained_fps,
            "fps_percent_increase": float(fps_increase),
        }

        print(f"\n[BASELINE VS OPTIMIZED COMPARISON]")
        print(f"  Total Per-Frame Latency: {b_total_mean:.2f} ms -> {total_stats['mean_ms']:.2f} ms ({speedup_total:.2f}x faster)")
        print(f"  Waste Detection Latency: {b_waste_mean:.2f} ms -> {waste_stats['mean_ms']:.2f} ms ({speedup_waste:.2f}x faster)")
        print(f"  Person Detection Latency:{b_person_mean:.2f} ms -> {person_stats['mean_ms']:.2f} ms ({speedup_person:.2f}x faster)")
        print(f"  Throughput (FPS):        {b_fps:.2f} FPS -> {sustained_fps:.2f} FPS (+{fps_increase:.1f}%)")

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "torch_threads": int(configured_threads),
            "cv2_threads": cv2.getNumThreads(),
            "inference_mode": True,
            "waste_checkpoint": str(MODEL_WASTE_PATH.relative_to(REPO_ROOT)),
            "waste_size_mb": float(MODEL_WASTE_PATH.stat().st_size / 1024 / 1024),
            "person_checkpoint": str(MODEL_PERSON_PATH.relative_to(REPO_ROOT)),
            "person_size_mb": float(MODEL_PERSON_PATH.stat().st_size / 1024 / 1024),
        },
        "model_loading_seconds": {
            "person": t_load_person,
            "waste": t_load_waste,
            "combined": t_load_person + t_load_waste,
        },
        "latency_breakdown": {
            "person_detector": person_stats,
            "waste_detector": waste_stats,
            "tracking": tracking_stats,
            "association": assoc_stats,
            "total": total_stats,
        },
        "throughput": {
            "sustained_fps": sustained_fps,
        },
        "resources": {
            "ram_initial_mb": ram_initial_mb,
            "ram_final_mb": ram_final_mb,
            "ram_delta_mb": ram_delta_mb,
            "cpu_mean_percent": float(np.mean(cpu_samples)),
        },
        "accuracy_sample": accuracy_sample,
        "comparison_vs_baseline": comparison,
    }

    with open(OPTIMIZED_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[RESULTS SAVED TO {OPTIMIZED_RESULTS_PATH}]")
    return results


if __name__ == "__main__":
    profile_optimized()
