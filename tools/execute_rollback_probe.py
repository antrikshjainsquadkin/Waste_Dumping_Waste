"""Isolated Rollback Verification Probe Script.
Tests:
1. Checksums of both 3-class and 8-class models.
2. 3-class detector loading & taxonomy validation.
3. Webcam image detection (bottle localization, confidence, class, filter preservation).
4. CPU inference latency benchmark (warmup + 30 iterations).
5. ApplicationCoordinator integration with config/settings.yaml and isolated outputs.
"""

import gc
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.coordination.coordinator import ApplicationCoordinator
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import (
    EXPECTED_3CLASS_NAMES,
    EXPECTED_3CLASS_SHA256,
    EXPECTED_8CLASS_NAMES,
    EXPECTED_8CLASS_SHA256,
    WasteDetector,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rollback_probe")

OUTPUT_DIR = PROJECT_ROOT / "validation" / "model_rollback" / "run_01"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def run_probe():
    results = {}
    logger.info("--- Step 1: Checksum Verification ---")
    model_3class_path = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
    model_8class_path = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m_8class.pt"

    sha_3class = sha256_file(model_3class_path)
    sha_8class = sha256_file(model_8class_path)

    logger.info("3-class model SHA-256: %s (Expected: %s)", sha_3class, EXPECTED_3CLASS_SHA256)
    logger.info("8-class model SHA-256: %s (Expected: %s)", sha_8class, EXPECTED_8CLASS_SHA256)

    assert sha_3class == EXPECTED_3CLASS_SHA256, "3-class SHA mismatch!"
    assert sha_8class == EXPECTED_8CLASS_SHA256, "8-class SHA mismatch!"

    results["checksums"] = {
        "model_3class": {"path": str(model_3class_path), "sha256": sha_3class, "match": True},
        "model_8class": {"path": str(model_8class_path), "sha256": sha_8class, "match": True},
    }

    logger.info("--- Step 2: Settings.yaml Verification ---")
    settings_path = PROJECT_ROOT / "config" / "settings.yaml"
    with open(settings_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    waste_cfg = cfg["models"]["waste"]
    assert waste_cfg["model_path"] == "models/waste/waste_detection_yolo11m.pt"
    assert waste_cfg["expected_sha256"] == EXPECTED_3CLASS_SHA256
    results["settings_verified"] = {
        "model_path": waste_cfg["model_path"],
        "expected_sha256": waste_cfg["expected_sha256"],
        "category_mapping": waste_cfg["category_mapping"],
    }

    logger.info("--- Step 3: Instantiate WasteDetector (Active 3-class) ---")
    detector = WasteDetector(
        model_path=model_3class_path,
        verify_sha256=True,
        expected_sha256=EXPECTED_3CLASS_SHA256,
        category_mapping=waste_cfg["category_mapping"],
    )
    logger.info("Detector task: %s, class_names: %s", detector.task, detector.class_names)
    assert detector.class_names == EXPECTED_3CLASS_NAMES
    results["detector_taxonomy"] = detector.class_names

    logger.info("--- Step 4: Detection on webcam_raw.jpg ---")
    img_path = PROJECT_ROOT / "validation" / "real_world_test_8class" / "run_02" / "webcam_raw.jpg"
    img = cv2.imread(str(img_path))
    assert img is not None, f"Failed to load webcam image from {img_path}"
    h_img, w_img = img.shape[:2]

    # Person detection first
    p_detector = PersonDetector(
        model_path=str(PROJECT_ROOT / "models" / "person" / "person_detector.pt"),
        confidence_threshold=0.35,
        image_size=416,
    )
    person_detections = p_detector.detect(img)
    person_boxes = [p.bbox for p in person_detections]
    logger.info("Person detections count: %d", len(person_detections))

    # Waste detection
    waste_detections = detector.detect(img, person_boxes=person_boxes)
    logger.info("Raw/filtered waste detections count: %d", len(waste_detections))

    waste_results = []
    annotated = img.copy()

    # Draw person boxes in blue
    for p in person_detections:
        pb = p.bbox
        cv2.rectangle(annotated, (int(pb.x1), int(pb.y1)), (int(pb.x2), int(pb.y2)), (255, 0, 0), 2)
        cv2.putText(
            annotated,
            f"Person {p.confidence:.2f}",
            (int(pb.x1), max(15, int(pb.y1) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1,
        )

    for w in waste_detections:
        wb = w.bbox
        rel_area = (wb.area / (w_img * h_img)) * 100.0
        det_info = {
            "class_name": w.class_name,
            "confidence": float(w.confidence),
            "box": [float(wb.x1), float(wb.y1), float(wb.x2), float(wb.y2)],
            "box_width": float(wb.width),
            "box_height": float(wb.height),
            "rel_area_percent": float(rel_area),
        }
        waste_results.append(det_info)
        logger.info(
            "Detected: %s (conf=%.3f, box=[%.1f, %.1f, %.1f, %.1f], rel_area=%.2f%%)",
            w.class_name,
            w.confidence,
            wb.x1,
            wb.y1,
            wb.x2,
            wb.y2,
            rel_area,
        )

        # Draw waste boxes in green
        cv2.rectangle(annotated, (int(wb.x1), int(wb.y1)), (int(wb.x2), int(wb.y2)), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"{w.class_name} {w.confidence:.2f}",
            (int(wb.x1), max(15, int(wb.y1) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    annotated_out_path = OUTPUT_DIR / "webcam_rollback_detection.jpg"
    cv2.imwrite(str(annotated_out_path), annotated)
    logger.info("Saved annotated detection to %s", annotated_out_path)

    results["webcam_detection"] = {
        "image_size": [w_img, h_img],
        "person_count": len(person_detections),
        "waste_detections": waste_results,
        "rejection_stats": detector.get_rejection_stats(),
    }

    # Clean up detectors before benchmark
    del p_detector
    gc.collect()

    logger.info("--- Step 5: CPU Latency Benchmark (30 iterations) ---")
    torch.set_num_threads(4)
    # Warmup
    for _ in range(5):
        _ = detector.detect(img)

    latencies = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = detector.detect(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_lat = float(np.mean(latencies))
    p50_lat = float(np.percentile(latencies, 50))
    p95_lat = float(np.percentile(latencies, 95))
    fps_est = 1000.0 / mean_lat if mean_lat > 0 else 0.0

    logger.info(
        "Latency: mean=%.2f ms, p50=%.2f ms, p95=%.2f ms (~%.1f FPS)",
        mean_lat,
        p50_lat,
        p95_lat,
        fps_est,
    )

    results["benchmark"] = {
        "mean_latency_ms": mean_lat,
        "p50_latency_ms": p50_lat,
        "p95_latency_ms": p95_lat,
        "approx_fps": fps_est,
    }

    del detector
    gc.collect()

    logger.info("--- Step 6: ApplicationCoordinator Integration Test ---")
    coord_evidence_dir = OUTPUT_DIR / "evidence"
    coord_csv_path = OUTPUT_DIR / "events.csv"
    coord_evidence_dir.mkdir(parents=True, exist_ok=True)

    # Instantiate coordinator with settings.yaml
    coordinator = ApplicationCoordinator(settings_path=str(settings_path))

    # Override evidence/csv paths safely to isolated output directory
    coordinator.config["evidence"]["output_dir"] = str(coord_evidence_dir)
    coordinator.config["storage"]["csv_path"] = str(coord_csv_path)
    coordinator.storage.csv_path = coord_csv_path
    coordinator.evidence_recorder.output_dir = coord_evidence_dir

    logger.info("Coordinator initialized successfully.")
    logger.info("Waste model active in coordinator: %s", coordinator.waste_detector.model_path)
    logger.info("Waste classes in coordinator: %s", coordinator.waste_detector.class_names)
    assert coordinator.waste_detector.class_names == EXPECTED_3CLASS_NAMES

    # Process 25 frames through coordinator pipeline
    video_source = PROJECT_ROOT / "data" / "test_clip.mp4"
    if video_source.is_file():
        logger.info("Processing frames from %s through coordinator...", video_source)
        cap = cv2.VideoCapture(str(video_source))
        frames_processed = 0
        while frames_processed < 25:
            ret, frame = cap.read()
            if not ret:
                break
            # Run one pipeline step
            coordinator.process_frame(frame, frames_processed / 30.0)
            frames_processed += 1
        cap.release()
        logger.info("Successfully processed %d frames through full coordinator pipeline.", frames_processed)
        results["coordinator_smoke_test"] = {
            "status": "success",
            "frames_processed": frames_processed,
            "waste_detector_active": str(coordinator.waste_detector.model_path),
            "waste_classes": coordinator.waste_detector.class_names,
        }
    else:
        logger.warning("test.mp4 not found, skipped video smoke test")

    # Save probe results JSON
    json_path = OUTPUT_DIR / "rollback_probe_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved rollback probe results to %s", json_path)
    logger.info("=== Isolated Rollback Probe Completed Successfully ===")


if __name__ == "__main__":
    run_probe()
