"""300-Frame Reproducibility Performance Benchmark for Waste Dumping Detection System V2.

Executes 3 independent benchmark runs of 100 frames each (total 300 measured frames)
following a 5-frame warm-up on identical real-world video input.
Measures:
1. Model loading times
2. Isolated model inference (Waste YOLO11m and Person YOLO11n)
3. Preprocessing / decoding latency
4. Tracking and Association latencies
5. Full algorithmic pipeline per-frame latency
6. End-to-end video processing latency
7. CPU and RAM metrics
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

OUTPUT_DIR = REPO_ROOT / "validation" / "benchmark_run"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "reproducibility_300frames_results.json"

VIDEO_PATH = REPO_ROOT / "validation" / "P10_1" / "external" / "pexels" / "5698059-hd_1920_1080_30fps.mp4"
MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"


def run_benchmark():
    settings_path = REPO_ROOT / "config" / "settings.yaml"
    with open(settings_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    configured_threads = cfg.get("system", {}).get("num_threads", 2)
    torch.set_num_threads(int(configured_threads))
    cv2.setNumThreads(1)

    process = psutil.Process(os.getpid())
    gc.collect()
    ram_initial_mb = process.memory_info().rss / (1024 * 1024)

    print("=" * 80)
    print(" 300-FRAME REPRODUCIBILITY PERFORMANCE BENCHMARK (3 INDEPENDENT RUNS)")
    print("=" * 80)
    print(f"Video Source:         {VIDEO_PATH.name} ({VIDEO_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Configured Threads:   PyTorch={torch.get_num_threads()}, cv2={cv2.getNumThreads()}")
    print(f"Initial Process RAM:  {ram_initial_mb:.2f} MB")

    # 1. Model Loading
    t0 = time.perf_counter()
    person_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
    t_load_person = time.perf_counter() - t0

    t0 = time.perf_counter()
    waste_detector = WasteDetector(MODEL_WASTE_PATH, confidence_threshold=0.25, image_size=416, device="cpu", verify_sha256=True)
    t_load_waste = time.perf_counter() - t0

    print(f"Model Load Latencies: Person={t_load_person:.3f}s, Waste={t_load_waste:.3f}s, Total={t_load_person + t_load_waste:.3f}s")

    # 2. Warm-up (5 frames)
    print("\nExecuting 5-frame warmup...")
    cap_warmup = cv2.VideoCapture(str(VIDEO_PATH))
    for _ in range(5):
        ret, frame = cap_warmup.read()
        if not ret: break
        p_res = person_detector.detect(frame)
        _ = waste_detector.detect(frame, person_boxes=[p.bbox for p in p_res])
    cap_warmup.release()
    print("Warmup complete.")

    # 3. 3 Independent Runs of 100 Frames Each
    runs_data = []
    all_decode_lats = []
    all_person_lats = []
    all_waste_lats = []
    all_tracking_lats = []
    all_assoc_lats = []
    all_pipeline_lats = []
    all_end_to_end_lats = []
    all_cpu_samples = []

    for run_idx in range(1, 4):
        print(f"\n--- RUN {run_idx} / 3 (100 Frames) ---")
        cap = cv2.VideoCapture(str(VIDEO_PATH))
        tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
        zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
        assoc_engine = PersonWasteAssociationEngine(zone_manager=zones)

        run_decode = []
        run_person = []
        run_waste = []
        run_track = []
        run_assoc = []
        run_pipeline = []
        run_e2e = []

        t_run_start = time.perf_counter()

        for f_idx in range(100):
            t_frame_start = time.perf_counter()

            # Decode
            t0 = time.perf_counter()
            ret, frame = cap.read()
            dt_decode = (time.perf_counter() - t0) * 1000
            if not ret: break
            run_decode.append(dt_decode)

            ts = time.time()
            t_pipe_start = time.perf_counter()

            # Person detection
            t0 = time.perf_counter()
            p_res = person_detector.detect(frame)
            dt_person = (time.perf_counter() - t0) * 1000
            run_person.append(dt_person)

            # Waste detection
            t0 = time.perf_counter()
            w_res = waste_detector.detect(frame, person_boxes=[p.bbox for p in p_res])
            dt_waste = (time.perf_counter() - t0) * 1000
            run_waste.append(dt_waste)

            # Tracking
            t0 = time.perf_counter()
            tr_p, tr_w = tracker.update(p_res, w_res, f_idx, ts)
            dt_track = (time.perf_counter() - t0) * 1000
            run_track.append(dt_track)

            # Association
            t0 = time.perf_counter()
            events = assoc_engine.process_frame(tr_p, tr_w, frame.shape[1], frame.shape[0], f_idx, ts)
            dt_assoc = (time.perf_counter() - t0) * 1000
            run_assoc.append(dt_assoc)

            dt_pipeline = (time.perf_counter() - t_pipe_start) * 1000
            run_pipeline.append(dt_pipeline)

            dt_e2e = (time.perf_counter() - t_frame_start) * 1000
            run_e2e.append(dt_e2e)

            if f_idx % 10 == 0:
                all_cpu_samples.append(psutil.cpu_percent(interval=None))

        cap.release()
        t_run_duration = time.perf_counter() - t_run_start

        run_fps_pipeline = 1000.0 / np.mean(run_pipeline)
        run_fps_e2e = len(run_e2e) / t_run_duration

        print(f"  Pipeline Mean Latency: {np.mean(run_pipeline):.2f} ms | p95: {np.percentile(run_pipeline, 95):.2f} ms | FPS: {run_fps_pipeline:.2f}")
        print(f"  End-to-End Latency:    {np.mean(run_e2e):.2f} ms | p95: {np.percentile(run_e2e, 95):.2f} ms | FPS: {run_fps_e2e:.2f}")

        runs_data.append({
            "run_index": run_idx,
            "frames_measured": len(run_e2e),
            "pipeline_mean_ms": float(np.mean(run_pipeline)),
            "pipeline_p95_ms": float(np.percentile(run_pipeline, 95)),
            "pipeline_fps": float(run_fps_pipeline),
            "e2e_mean_ms": float(np.mean(run_e2e)),
            "e2e_p95_ms": float(np.percentile(run_e2e, 95)),
            "e2e_fps": float(run_fps_e2e),
            "waste_mean_ms": float(np.mean(run_waste)),
            "person_mean_ms": float(np.mean(run_person)),
            "decode_mean_ms": float(np.mean(run_decode)),
        })

        all_decode_lats.extend(run_decode)
        all_person_lats.extend(run_person)
        all_waste_lats.extend(run_waste)
        all_tracking_lats.extend(run_track)
        all_assoc_lats.extend(run_assoc)
        all_pipeline_lats.extend(run_pipeline)
        all_end_to_end_lats.extend(run_e2e)

    ram_final_mb = process.memory_info().rss / (1024 * 1024)
    ram_delta_mb = ram_final_mb - ram_initial_mb

    def compute_stats(arr):
        return {
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "median_ms": float(np.median(arr)),
            "p90_ms": float(np.percentile(arr, 90)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(np.min(arr)),
            "max_ms": float(np.max(arr)),
        }

    agg_decode = compute_stats(all_decode_lats)
    agg_person = compute_stats(all_person_lats)
    agg_waste = compute_stats(all_waste_lats)
    agg_track = compute_stats(all_tracking_lats)
    agg_assoc = compute_stats(all_assoc_lats)
    agg_pipeline = compute_stats(all_pipeline_lats)
    agg_e2e = compute_stats(all_end_to_end_lats)

    sustained_pipeline_fps = 1000.0 / agg_pipeline["mean_ms"]
    sustained_e2e_fps = 1000.0 / agg_e2e["mean_ms"]

    print("\n" + "=" * 80)
    print(" AGGREGATE RESULTS ACROSS 300 MEASURED FRAMES")
    print("=" * 80)
    print(f"Video Frame Decode:      Mean {agg_decode['mean_ms']:.2f} ms | p95 {agg_decode['p95_ms']:.2f} ms")
    print(f"Person Detection:        Mean {agg_person['mean_ms']:.2f} ms | p95 {agg_person['p95_ms']:.2f} ms")
    print(f"Waste Detection:         Mean {agg_waste['mean_ms']:.2f} ms | p95 {agg_waste['p95_ms']:.2f} ms")
    print(f"Multi-Object Tracking:   Mean {agg_track['mean_ms']:.2f} ms | p95 {agg_track['p95_ms']:.2f} ms")
    print(f"Spatiotemporal Assoc:    Mean {agg_assoc['mean_ms']:.2f} ms | p95 {agg_assoc['p95_ms']:.2f} ms")
    print(f"ALGORITHMIC PIPELINE:    Mean {agg_pipeline['mean_ms']:.2f} ms | p95 {agg_pipeline['p95_ms']:.2f} ms | FPS: {sustained_pipeline_fps:.2f}")
    print(f"FULL END-TO-END (w/IO):  Mean {agg_e2e['mean_ms']:.2f} ms | p95 {agg_e2e['p95_ms']:.2f} ms | FPS: {sustained_e2e_fps:.2f}")
    print(f"RAM Footprint:           Initial={ram_initial_mb:.2f} MB, Final={ram_final_mb:.2f} MB (Delta: +{ram_delta_mb:.2f} MB)")
    print(f"CPU Utilization Mean:    {float(np.mean(all_cpu_samples)):.1f}%")

    output_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_contract": {
            "total_frames_measured": len(all_pipeline_lats),
            "independent_runs": len(runs_data),
            "frames_per_run": 100,
            "warmup_frames": 5,
            "video_input": str(VIDEO_PATH.name),
            "resolution": "1920x1080 -> 416x416 inference",
            "threads_pytorch": int(configured_threads),
            "threads_cv2": cv2.getNumThreads(),
        },
        "model_loading_seconds": {
            "person": t_load_person,
            "waste": t_load_waste,
            "total": t_load_person + t_load_waste,
        },
        "component_latencies_ms": {
            "frame_decode": agg_decode,
            "person_detector": agg_person,
            "waste_detector": agg_waste,
            "tracking": agg_track,
            "association": agg_assoc,
            "algorithmic_pipeline": agg_pipeline,
            "end_to_end": agg_e2e,
        },
        "throughput_fps": {
            "algorithmic_pipeline": sustained_pipeline_fps,
            "end_to_end": sustained_e2e_fps,
        },
        "memory_and_cpu": {
            "ram_initial_mb": ram_initial_mb,
            "ram_final_mb": ram_final_mb,
            "ram_delta_mb": ram_delta_mb,
            "cpu_mean_percent": float(np.mean(all_cpu_samples)),
        },
        "individual_runs": runs_data,
        "run_variance": {
            "pipeline_fps_std": float(np.std([r["pipeline_fps"] for r in runs_data])),
            "pipeline_mean_ms_std": float(np.std([r["pipeline_mean_ms"] for r in runs_data])),
            "e2e_fps_std": float(np.std([r["e2e_fps"] for r in runs_data])),
        }
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\n[Saved benchmark results to {OUTPUT_FILE}]")
    return output_payload


if __name__ == "__main__":
    run_benchmark()
