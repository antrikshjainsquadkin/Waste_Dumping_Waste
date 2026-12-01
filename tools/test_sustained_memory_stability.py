"""Sustained Memory Stability and Leak Probe for Waste Dumping Detection V2.

Runs an extended video processing session across multiple looped cycles
(500+ frames) measuring RSS memory, peak memory, frame buffer size, and tracking state.
Evaluates memory stability slope and checks for resource leaks.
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
OUTPUT_FILE = OUTPUT_DIR / "sustained_memory_stability_results.json"

VIDEO_PATH = REPO_ROOT / "validation" / "P10_1" / "external" / "pexels" / "5698059-hd_1920_1080_30fps.mp4"
MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"


def run_sustained_stability_test(target_frames: int = 500, sample_interval: int = 25):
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
    print(" SUSTAINED MEMORY STABILITY & LEAK AUDIT")
    print("=" * 80)
    print(f"Target Frames:        {target_frames}")
    print(f"Video Source:         {VIDEO_PATH.name}")
    print(f"Sampling Interval:    Every {sample_interval} frames")
    print(f"Initial Process RSS:  {ram_initial_mb:.2f} MB")

    person_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
    waste_detector = WasteDetector(MODEL_WASTE_PATH, confidence_threshold=0.25, image_size=416, device="cpu", verify_sha256=True)
    tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
    zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
    assoc_engine = PersonWasteAssociationEngine(zone_manager=zones)

    ram_after_load_mb = process.memory_info().rss / (1024 * 1024)
    print(f"RSS After Models Load:{ram_after_load_mb:.2f} MB (+{ram_after_load_mb - ram_initial_mb:.2f} MB)")

    memory_samples = []
    frame_latencies = []
    failures = 0
    frames_processed = 0

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    t_test_start = time.perf_counter()

    while frames_processed < target_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            # Loop the video for continuous sustained stress testing
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret or frame is None:
                failures += 1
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

        if frames_processed % sample_interval == 0 or frames_processed == target_frames:
            current_rss_mb = process.memory_info().rss / (1024 * 1024)
            # Track history lengths
            person_tracks_count = len(tracker.person_tracker._active_tracks)
            waste_tracks_count = len(tracker.waste_tracker._active_tracks)
            memory_samples.append({
                "frame": frames_processed,
                "rss_mb": float(current_rss_mb),
                "elapsed_s": float(time.perf_counter() - t_test_start),
                "person_tracks": person_tracks_count,
                "waste_tracks": waste_tracks_count,
            })
            avg_fps = frames_processed / (time.perf_counter() - t_test_start)
            print(f"  Frame {frames_processed:04d} / {target_frames}: RSS = {current_rss_mb:.2f} MB | Active Tracks (P={person_tracks_count}, W={waste_tracks_count}) | Avg FPS = {avg_fps:.2f}")

    cap.release()
    t_total_seconds = time.perf_counter() - t_test_start

    ram_final_mb = process.memory_info().rss / (1024 * 1024)
    rss_values = [s["rss_mb"] for s in memory_samples]
    peak_rss_mb = max(rss_values) if rss_values else ram_final_mb

    # Linear regression slope to measure MB/frame or MB/minute leak rate
    if len(memory_samples) >= 3:
        # Check slope between frame 100 and final frame (steady-state slope)
        steady_samples = [s for s in memory_samples if s["frame"] >= 100]
        if len(steady_samples) >= 2:
            x = np.array([s["frame"] for s in steady_samples])
            y = np.array([s["rss_mb"] for s in steady_samples])
            slope_mb_per_frame, intercept = np.polyfit(x, y, 1)
            steady_delta_mb = y[-1] - y[0]
        else:
            x = np.array([s["frame"] for s in memory_samples])
            y = np.array([s["rss_mb"] for s in memory_samples])
            slope_mb_per_frame, intercept = np.polyfit(x, y, 1)
            steady_delta_mb = y[-1] - y[0]
    else:
        slope_mb_per_frame = 0.0
        steady_delta_mb = 0.0

    slope_mb_per_100_frames = slope_mb_per_frame * 100

    print("\n" + "=" * 80)
    print(" SUSTAINED MEMORY STABILITY SUMMARY")
    print("=" * 80)
    print(f"Total Frames Processed:   {frames_processed}")
    print(f"Total Duration:           {t_total_seconds:.2f} s ({t_total_seconds / 60:.2f} minutes)")
    print(f"Failures / Exceptions:    {failures}")
    print(f"Sustained Processing FPS: {frames_processed / t_total_seconds:.2f} FPS")
    print(f"Initial Process RSS:      {ram_initial_mb:.2f} MB")
    print(f"Post-Load RSS:            {ram_after_load_mb:.2f} MB")
    print(f"Final Process RSS:        {ram_final_mb:.2f} MB")
    print(f"Peak Process RSS:         {peak_rss_mb:.2f} MB")
    print(f"Steady-State Delta:       {steady_delta_mb:+.2f} MB")
    print(f"Linear Memory Drift:      {slope_mb_per_100_frames:+.3f} MB per 100 frames")

    # Leak evaluation verdict
    # A true memory leak exhibits continuous positive slope (> 5 MB per 100 frames)
    is_memory_stable = abs(slope_mb_per_100_frames) < 3.0
    print(f"Memory Stability Verdict: {'STABLE (NO LEAK DETECTED)' if is_memory_stable else 'UNSTABLE / DRIFT DETECTED'}")

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_parameters": {
            "target_frames": target_frames,
            "actual_frames_processed": frames_processed,
            "total_duration_seconds": float(t_total_seconds),
            "video_source": str(VIDEO_PATH.name),
            "failures": failures,
        },
        "memory_metrics_mb": {
            "initial_rss": float(ram_initial_mb),
            "post_load_rss": float(ram_after_load_mb),
            "peak_rss": float(peak_rss_mb),
            "final_rss": float(ram_final_mb),
            "total_delta_mb": float(ram_final_mb - ram_initial_mb),
            "steady_state_delta_mb": float(steady_delta_mb),
            "slope_mb_per_100_frames": float(slope_mb_per_100_frames),
        },
        "performance": {
            "mean_fps": float(frames_processed / t_total_seconds),
            "mean_latency_ms": float(np.mean(frame_latencies)),
            "p95_latency_ms": float(np.percentile(frame_latencies, 95)),
        },
        "samples": memory_samples,
        "is_memory_stable": bool(is_memory_stable),
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Saved sustained stability report to {OUTPUT_FILE}]")
    return results


if __name__ == "__main__":
    run_sustained_stability_test(target_frames=500, sample_interval=25)
