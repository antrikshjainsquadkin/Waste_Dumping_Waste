"""Reproducible local Windows deployment benchmark (startup, latency, FPS, CPU, RAM, shutdown)."""

import os
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import psutil
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

VIDEO_PATH = REPO_ROOT / "validation" / "incoming_whatsapp" / "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"


def run_benchmark(label: str):
    proc = psutil.Process(os.getpid())
    rss_init_mb = proc.memory_info().rss / (1024 * 1024)
    proc.cpu_percent(interval=None)  # prime CPU counter

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["evidence"]["output_dir"] = str(tmp / "evidence")
        cfg["storage"]["csv_path"] = str(tmp / "events.csv")
        cfg_path = tmp / "settings.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        t0 = time.perf_counter()
        coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=REPO_ROOT / "config" / "zones.yaml")
        ok = coord.initialize(source_override=str(VIDEO_PATH))
        startup_s = time.perf_counter() - t0
        rss_after_init_mb = proc.memory_info().rss / (1024 * 1024)

        if not ok or not coord.camera or not coord.camera.open():
            raise RuntimeError("Failed to initialize or open video source")

        frame_latencies_ms = []
        rss_samples_mb = []
        cpu_samples = []
        first_frame_ms = None
        t_loop_start = time.perf_counter()

        try:
            for frame, ts, f_idx in coord.camera.stream():
                tf0 = time.perf_counter()
                coord.frame_count += 1
                p_dets = coord.person_detector.detect(frame)
                w_dets = coord.waste_detector.detect(frame, person_boxes=[d.bbox for d in p_dets])
                tp, tw = coord.tracker.update(p_dets, w_dets, f_idx, ts)
                h_f, w_f = frame.shape[:2]
                coord.association_engine.process_frame(tp, tw, w_f, h_f, f_idx, ts)
                coord.evidence_recorder.check_pending(ts)
                lat_ms = (time.perf_counter() - tf0) * 1000.0
                frame_latencies_ms.append(lat_ms)
                if first_frame_ms is None:
                    first_frame_ms = lat_ms
                if f_idx % 10 == 0:
                    rss_samples_mb.append(proc.memory_info().rss / (1024 * 1024))
                    cpu_samples.append(proc.cpu_percent(interval=None))
        finally:
            t_shut0 = time.perf_counter()
            coord.stop()
            shutdown_s = time.perf_counter() - t_shut0

        total_loop_s = time.perf_counter() - t_loop_start
        rss_end_mb = proc.memory_info().rss / (1024 * 1024)
        arr = np.array(frame_latencies_ms, dtype=np.float64)
        processed_fps = len(arr) / total_loop_s if total_loop_s > 0 else 0.0
        buf_len = len(coord.camera.buffer) if coord.camera else 0

        print(f"\n=== BENCHMARK [{label}] ===")
        print(f"Video: {VIDEO_PATH.name} | Frames: {len(arr)} | Source FPS: {coord.camera.fps:.3f}")
        print(f"Startup: {startup_s:.3f}s | First-frame latency: {first_frame_ms:.1f}ms | Shutdown: {shutdown_s*1000:.2f}ms")
        print(f"Throughput: {processed_fps:.2f} FPS (total loop {total_loop_s:.2f}s)")
        print(f"Latency ms: avg={arr.mean():.1f}, p50={np.percentile(arr,50):.1f}, p95={np.percentile(arr,95):.1f}")
        print(f"CPU %: avg={np.mean(cpu_samples):.1f}, peak={np.max(cpu_samples):.1f}")
        print(f"RAM MB: init={rss_init_mb:.1f}, post_init={rss_after_init_mb:.1f}, avg={np.mean(rss_samples_mb):.1f}, peak={np.max(rss_samples_mb):.1f}, end={rss_end_mb:.1f}, growth={rss_end_mb-rss_after_init_mb:+.1f}")
        print(f"Buffer len at end: {buf_len} (max {coord.camera.buffer.max_frames})")


if __name__ == "__main__":
    run_benchmark(sys.argv[1] if len(sys.argv) > 1 else "baseline")
