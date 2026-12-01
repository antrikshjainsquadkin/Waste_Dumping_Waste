"""Thirty-Minute Sustained Memory Stability and Leak Verification Harness.

Runs continuous video processing across 30.0 minutes (1,800 seconds) of execution
measuring RSS, peak RSS, final RSS, tracking buffer sizes, inference retention,
exceptions, and memory slope.
"""

import gc
import json
import logging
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
OUTPUT_FILE = OUTPUT_DIR / "thirty_minute_memory_stability_results.json"

VIDEO_PATH = REPO_ROOT / "validation" / "P10_1" / "external" / "pexels" / "5698059-hd_1920_1080_30fps.mp4"
MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"


def run_30min_stability_test(target_duration_seconds: float = 1800.0, sample_interval_seconds: float = 30.0):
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
    print(" 30-MINUTE SUSTAINED MEMORY STABILITY & RESOURCE CLEANUP AUDIT")
    print("=" * 80)
    print(f"Target Duration:        {target_duration_seconds:.1f} s ({target_duration_seconds / 60:.1f} minutes)")
    print(f"Video Source:           {VIDEO_PATH.name}")
    print(f"Sample Interval:        Every {sample_interval_seconds:.1f} seconds")
    print(f"Initial Process RSS:    {ram_initial_mb:.2f} MB")

    person_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
    waste_detector = WasteDetector(MODEL_WASTE_PATH, confidence_threshold=0.25, image_size=416, device="cpu", verify_sha256=True)
    tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
    zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
    assoc_engine = PersonWasteAssociationEngine(zone_manager=zones)

    ram_after_load_mb = process.memory_info().rss / (1024 * 1024)
    print(f"RSS After Models Load:  {ram_after_load_mb:.2f} MB (+{ram_after_load_mb - ram_initial_mb:.2f} MB)")

    memory_samples = []
    frame_latencies = []
    failures = 0
    frames_processed = 0
    video_loops = 0

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    t_test_start = time.perf_counter()
    next_sample_time = t_test_start + sample_interval_seconds

    try:
        while True:
            t_now = time.perf_counter()
            elapsed_total = t_now - t_test_start
            if elapsed_total >= target_duration_seconds:
                print(f"\n[Target duration reached: {elapsed_total:.2f} s >= {target_duration_seconds:.2f} s]")
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                video_loops += 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret or frame is None:
                    failures += 1
                    print(f"Warning: Failed to reload video at frame {frames_processed}, loop {video_loops}")
                    break

            t0 = time.perf_counter()
            ts = time.time()

            try:
                p_res = person_detector.detect(frame)
                w_res = waste_detector.detect(frame, person_boxes=[p.bbox for p in p_res])
                tr_p, tr_w = tracker.update(p_res, w_res, frames_processed, ts)
                events = assoc_engine.process_frame(tr_p, tr_w, frame.shape[1], frame.shape[0], frames_processed, ts)
            except Exception as e:
                failures += 1
                print(f"Error at frame {frames_processed}: {e}")

            dt = (time.perf_counter() - t0) * 1000
            frame_latencies.append(dt)
            frames_processed += 1

            if time.perf_counter() >= next_sample_time:
                current_rss_mb = process.memory_info().rss / (1024 * 1024)
                person_tracks_count = len(tracker.person_tracker._active_tracks)
                waste_tracks_count = len(tracker.waste_tracker._active_tracks)
                elapsed_s = time.perf_counter() - t_test_start
                avg_fps = frames_processed / max(0.001, elapsed_s)

                sample_entry = {
                    "elapsed_seconds": round(elapsed_s, 2),
                    "elapsed_minutes": round(elapsed_s / 60.0, 2),
                    "frame": frames_processed,
                    "video_loops": video_loops,
                    "rss_mb": round(float(current_rss_mb), 2),
                    "person_tracks": person_tracks_count,
                    "waste_tracks": waste_tracks_count,
                    "avg_fps": round(avg_fps, 2),
                }
                memory_samples.append(sample_entry)
                print(f"  [{elapsed_s/60.0:5.2f} min / {target_duration_seconds/60.0:.1f} min] Frame {frames_processed:05d} | RSS = {current_rss_mb:6.2f} MB | Tracks (P={person_tracks_count}, W={waste_tracks_count}) | Loops={video_loops} | Avg FPS = {avg_fps:.2f}")

                # Save intermediate snapshot every 5 samples so progress is persisted
                if len(memory_samples) % 5 == 0:
                    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                        json.dump({
                            "status": "RUNNING",
                            "frames_processed": frames_processed,
                            "elapsed_seconds": elapsed_s,
                            "current_rss_mb": current_rss_mb,
                            "samples": memory_samples,
                        }, f, indent=2)

                next_sample_time = time.perf_counter() + sample_interval_seconds

    finally:
        cap.release()

    t_total_seconds = time.perf_counter() - t_test_start
    gc.collect()
    ram_final_mb = process.memory_info().rss / (1024 * 1024)

    rss_values = [s["rss_mb"] for s in memory_samples]
    peak_rss_mb = max(rss_values) if rss_values else ram_final_mb

    # Steady-state analysis (samples after 5 minutes / 300 seconds)
    steady_samples = [s for s in memory_samples if s["elapsed_seconds"] >= 300.0]
    if len(steady_samples) >= 3:
        x_min = np.array([s["elapsed_minutes"] for s in steady_samples])
        y_rss = np.array([s["rss_mb"] for s in steady_samples])
        slope_mb_per_min, intercept = np.polyfit(x_min, y_rss, 1)
        steady_delta_mb = y_rss[-1] - y_rss[0]
    elif len(memory_samples) >= 2:
        x_min = np.array([s["elapsed_minutes"] for s in memory_samples])
        y_rss = np.array([s["rss_mb"] for s in memory_samples])
        slope_mb_per_min, intercept = np.polyfit(x_min, y_rss, 1)
        steady_delta_mb = y_rss[-1] - y_rss[0]
    else:
        slope_mb_per_min = 0.0
        steady_delta_mb = 0.0

    slope_mb_per_10_min = slope_mb_per_min * 10.0
    is_memory_stable = slope_mb_per_min < 1.0  # Less than 1 MB/min growth is stable

    is_full_30_min = t_total_seconds >= 1790.0 and target_duration_seconds >= 1790.0
    print("\n" + "=" * 80)
    print(" 30-MINUTE SUSTAINED MEMORY STABILITY SUMMARY")
    print("=" * 80)
    print(f"Total Execution Time:     {t_total_seconds:.2f} s ({t_total_seconds / 60:.2f} minutes)")
    print(f"Target Duration Achieved: {'YES (FULL 30 MIN)' if is_full_30_min else f'PARTIAL ({t_total_seconds / 60:.1f} of {target_duration_seconds / 60:.1f} min)'}")
    print(f"Total Frames Processed:   {frames_processed}")
    print(f"Total Video Loops:        {video_loops}")
    print(f"Failures / Exceptions:    {failures}")
    print(f"Mean Throughput:          {frames_processed / max(0.001, t_total_seconds):.2f} FPS")
    print(f"Initial Process RSS:      {ram_initial_mb:.2f} MB")
    print(f"Post-Load RSS:            {ram_after_load_mb:.2f} MB")
    print(f"Peak Process RSS:         {peak_rss_mb:.2f} MB")
    print(f"Final Process RSS:        {ram_final_mb:.2f} MB")
    print(f"Steady-State Delta:       {steady_delta_mb:+.2f} MB")
    print(f"Steady-State Drift Rate:  {slope_mb_per_min:+.3f} MB / min ({slope_mb_per_10_min:+.2f} MB / 10 min)")
    print(f"Memory Stability Verdict: {'PASS (BOUNDED & STABLE)' if is_memory_stable else 'FAIL (LEAK DETECTED)'}")

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "COMPLETED" if t_total_seconds >= (target_duration_seconds - 5.0) else "TERMINATED_EARLY",
        "parameters": {
            "target_duration_seconds": target_duration_seconds,
            "actual_duration_seconds": round(float(t_total_seconds), 2),
            "actual_duration_minutes": round(float(t_total_seconds / 60.0), 2),
            "video_source": str(VIDEO_PATH.name),
            "video_loops": video_loops,
            "sample_interval_seconds": sample_interval_seconds,
            "configured_threads": int(configured_threads),
        },
        "performance": {
            "total_frames_processed": frames_processed,
            "mean_fps": round(float(frames_processed / max(0.001, t_total_seconds)), 2),
            "mean_latency_ms": round(float(np.mean(frame_latencies)), 2) if frame_latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(frame_latencies, 95)), 2) if frame_latencies else 0.0,
            "failures": failures,
        },
        "memory_mb": {
            "initial_rss": round(float(ram_initial_mb), 2),
            "post_load_rss": round(float(ram_after_load_mb), 2),
            "peak_rss": round(float(peak_rss_mb), 2),
            "final_rss": round(float(ram_final_mb), 2),
            "net_delta_mb": round(float(ram_final_mb - ram_initial_mb), 2),
            "steady_state_delta_mb": round(float(steady_delta_mb), 2),
            "drift_slope_mb_per_min": round(float(slope_mb_per_min), 4),
            "drift_slope_mb_per_10_min": round(float(slope_mb_per_10_min), 3),
        },
        "verdict": {
            "is_memory_stable": bool(is_memory_stable),
            "full_30_min_completed": bool(is_full_30_min),
        },
        "samples": memory_samples,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Saved 30-minute stability results to {OUTPUT_FILE}]")
    return results


if __name__ == "__main__":
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0
    run_30min_stability_test(target_duration_seconds=dur, sample_interval_seconds=30.0)
