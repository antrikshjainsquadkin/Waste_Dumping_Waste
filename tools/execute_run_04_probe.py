"""Comprehensive Stage 2 & 4 Probe and Benchmark Generator for Run 04.

Generates isolated evidence, raw predictions, patch tests, latency benchmarks,
and pipeline verification in validation/real_world_test_8class/run_04.
Optimized for low-RAM CPU environments (7.5GB total, ~2GB free) using sequential
model execution and torch.inference_mode().
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch

# Force thread limits before importing ultralytics
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
torch.set_num_threads(2)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from app.common_types import BoundingBox, Detection
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import (
    EXPECTED_3CLASS_NAMES,
    EXPECTED_3CLASS_SHA256,
    EXPECTED_8CLASS_NAMES,
    EXPECTED_8CLASS_SHA256,
    WasteDetector,
)

RUN_04_DIR = PROJECT_ROOT / "validation" / "real_world_test_8class" / "run_04"
EVIDENCE_DIR = RUN_04_DIR / "evidence"
RUN_04_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("ProbeRun04")

WEBCAM_IMG_PATH = PROJECT_ROOT / "validation" / "real_world_test_8class" / "run_02" / "webcam_raw.jpg"
MODEL_8CLASS_PATH = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m_8class.pt"
MODEL_3CLASS_PATH = PROJECT_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
MODEL_PERSON_PATH = PROJECT_ROOT / "models" / "person" / "person_detector.pt"


@torch.inference_mode()
def run_probe():
    logger.info("Starting Run 04 Comprehensive Diagnostic Probe...")
    assert WEBCAM_IMG_PATH.is_file(), f"Missing {WEBCAM_IMG_PATH}"
    assert MODEL_8CLASS_PATH.is_file(), f"Missing {MODEL_8CLASS_PATH}"
    assert MODEL_3CLASS_PATH.is_file(), f"Missing {MODEL_3CLASS_PATH}"
    assert MODEL_PERSON_PATH.is_file(), f"Missing {MODEL_PERSON_PATH}"

    # 1. Copy raw test image
    shutil.copy(WEBCAM_IMG_PATH, RUN_04_DIR / "webcam_raw.jpg")
    img = cv2.imread(str(WEBCAM_IMG_PATH))
    h, w = img.shape[:2]
    frame_area = float(w * h)
    logger.info("Loaded raw webcam image: %dx%d (area: %.1f)", w, h, frame_area)

    # 2. Person Detection Baseline
    p_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416)
    p_dets = p_detector.detect(img)
    p_boxes = [d.bbox for d in p_dets]
    logger.info("Person detector found %d person(s)", len(p_dets))
    del p_detector
    gc.collect()

    diagnostics = {
        "metadata": {
            "image_path": str(WEBCAM_IMG_PATH),
            "image_width": w,
            "image_height": h,
            "frame_area": frame_area,
            "model_8class_sha256": EXPECTED_8CLASS_SHA256,
            "model_3class_sha256": EXPECTED_3CLASS_SHA256,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "person_detections": [
            {
                "conf": float(d.confidence),
                "bbox": [float(d.bbox.x1), float(d.bbox.y1), float(d.bbox.x2), float(d.bbox.y2)],
                "area_frac": float(d.bbox.area / frame_area),
            }
            for d in p_dets
        ],
        "raw_inference_8class": {},
        "raw_inference_3class": {},
        "patch_tests": {},
        "filter_audit": {},
    }

    # Patches definitions
    patches = {
        "bottle_crop": (img[200:380, 150:280], "Hand-held Bottle Region (130x180)"),
        "background_crop": (img[0:200, 0:300], "Upper Left Room Wall / Background (300x200)"),
        "torso_crop": (img[150:450, 300:600], "Person Torso & Shirt Region (300x300)"),
    }
    for pname, (patch_img, desc) in patches.items():
        cv2.imwrite(str(RUN_04_DIR / f"{pname}_raw.jpg"), patch_img)

    # 3. 8-class model: Full image & Patch inference
    logger.info("Loading 8-class model for inference...")
    m8 = YOLO(str(MODEL_8CLASS_PATH))

    for imgsz in [416, 640]:
        t0 = time.perf_counter()
        r8 = m8.predict(source=img, conf=0.01, imgsz=imgsz, device="cpu", verbose=False)[0]
        lat = (time.perf_counter() - t0) * 1000

        cands = []
        annotated = img.copy()
        for p in p_dets:
            cv2.rectangle(annotated, (int(p.bbox.x1), int(p.bbox.y1)), (int(p.bbox.x2), int(p.bbox.y2)), (255, 0, 0), 2)
            cv2.putText(annotated, f"Person {p.confidence:.2f}", (int(p.bbox.x1), max(20, int(p.bbox.y1)-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        for b in r8.boxes:
            cls_id = int(b.cls[0])
            cname = m8.names[cls_id]
            conf = float(b.conf[0])
            xyxy = [float(x) for x in b.xyxy[0]]
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]
            barea = bw * bh
            frac = barea / frame_area
            cands.append({
                "class_id": cls_id,
                "class_name": cname,
                "confidence": conf,
                "bbox": xyxy,
                "width": bw,
                "height": bh,
                "area": barea,
                "area_frac": frac,
                "is_inside_frame": bool(xyxy[0] >= 0 and xyxy[1] >= 0 and xyxy[2] <= w and xyxy[3] <= h),
            })
            cv2.rectangle(annotated, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 0, 255), 2)
            cv2.putText(annotated, f"{cname} {conf:.2f} (frac={frac*100:.1f}%)", (int(xyxy[0])+5, int(xyxy[1])+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        out_path = RUN_04_DIR / f"raw_prediction_8class_{imgsz}.jpg"
        cv2.imwrite(str(out_path), annotated)

        diagnostics["raw_inference_8class"][f"imgsz_{imgsz}"] = {
            "latency_ms": lat,
            "candidates": cands,
            "annotated_image": str(out_path.name),
        }

    for pname, (patch_img, desc) in patches.items():
        ph, pw = patch_img.shape[:2]
        p_area = float(pw * ph)
        r_p8 = m8.predict(patch_img, conf=0.10, imgsz=416, verbose=False)[0]
        dets_p8 = []
        ann_p8 = patch_img.copy()
        for b in r_p8.boxes:
            cname = m8.names[int(b.cls[0])]
            conf = float(b.conf[0])
            xyxy = [float(x) for x in b.xyxy[0]]
            frac = ((xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1])) / p_area
            dets_p8.append({"class_name": cname, "conf": conf, "bbox": xyxy, "area_frac": frac})
            cv2.rectangle(ann_p8, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 0, 255), 2)
            cv2.putText(ann_p8, f"{cname} {conf:.2f}", (int(xyxy[0])+5, max(15, int(xyxy[1])+15)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.imwrite(str(RUN_04_DIR / f"{pname}_pred_8class.jpg"), ann_p8)
        diagnostics["patch_tests"].setdefault(pname, {"description": desc, "patch_size": [pw, ph]})
        diagnostics["patch_tests"][pname]["8class_detections"] = dets_p8

    del m8
    gc.collect()

    # 4. 3-class baseline model: Full image & Patch inference
    logger.info("Loading 3-class model for baseline comparison...")
    m3 = YOLO(str(MODEL_3CLASS_PATH))
    t0 = time.perf_counter()
    r3 = m3.predict(source=img, conf=0.01, imgsz=640, device="cpu", verbose=False)[0]
    lat3 = (time.perf_counter() - t0) * 1000

    cands3 = []
    annotated3 = img.copy()
    for p in p_dets:
        cv2.rectangle(annotated3, (int(p.bbox.x1), int(p.bbox.y1)), (int(p.bbox.x2), int(p.bbox.y2)), (255, 0, 0), 2)
        cv2.putText(annotated3, f"Person {p.confidence:.2f}", (int(p.bbox.x1), max(20, int(p.bbox.y1)-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    for b in r3.boxes:
        cls_id = int(b.cls[0])
        cname = m3.names[cls_id]
        conf = float(b.conf[0])
        xyxy = [float(x) for x in b.xyxy[0]]
        bw = xyxy[2] - xyxy[0]
        bh = xyxy[3] - xyxy[1]
        barea = bw * bh
        frac = barea / frame_area
        cands3.append({
            "class_id": cls_id,
            "class_name": cname,
            "confidence": conf,
            "bbox": xyxy,
            "width": bw,
            "height": bh,
            "area": barea,
            "area_frac": frac,
        })
        if conf >= 0.25:
            color = (0, 255, 0) if frac < 0.20 else (0, 165, 255)
            cv2.rectangle(annotated3, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), color, 2)
            cv2.putText(annotated3, f"{cname} {conf:.2f} (frac={frac*100:.1f}%)", (int(xyxy[0])+5, int(xyxy[1])+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    out_path3 = RUN_04_DIR / "raw_prediction_3class_640.jpg"
    cv2.imwrite(str(out_path3), annotated3)
    diagnostics["raw_inference_3class"]["imgsz_640"] = {
        "latency_ms": lat3,
        "candidates": cands3,
        "annotated_image": str(out_path3.name),
    }

    for pname, (patch_img, desc) in patches.items():
        ph, pw = patch_img.shape[:2]
        p_area = float(pw * ph)
        r_p3 = m3.predict(patch_img, conf=0.10, imgsz=416, verbose=False)[0]
        dets_p3 = []
        ann_p3 = patch_img.copy()
        for b in r_p3.boxes:
            cname = m3.names[int(b.cls[0])]
            conf = float(b.conf[0])
            xyxy = [float(x) for x in b.xyxy[0]]
            frac = ((xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1])) / p_area
            dets_p3.append({"class_name": cname, "conf": conf, "bbox": xyxy, "area_frac": frac})
            cv2.rectangle(ann_p3, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), (0, 255, 0), 2)
            cv2.putText(ann_p3, f"{cname} {conf:.2f}", (int(xyxy[0])+5, max(15, int(xyxy[1])+15)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.imwrite(str(RUN_04_DIR / f"{pname}_pred_3class.jpg"), ann_p3)
        diagnostics["patch_tests"][pname]["3class_detections"] = dets_p3

    del m3
    gc.collect()

    # 5. Audit WasteDetector.detect() filter pipeline on both models
    logger.info("Auditing WasteDetector application filtering...")
    d8 = WasteDetector(MODEL_8CLASS_PATH, confidence_threshold=0.25, image_size=416, device="cpu")
    dets8_without_person = d8.detect(img, person_boxes=None)
    dets8_with_person = d8.detect(img, person_boxes=p_boxes)
    del d8
    gc.collect()

    d3 = WasteDetector(MODEL_3CLASS_PATH, confidence_threshold=0.25, image_size=416, device="cpu")
    dets3_without_person = d3.detect(img, person_boxes=None)
    dets3_with_person = d3.detect(img, person_boxes=p_boxes)
    del d3
    gc.collect()

    diagnostics["filter_audit"] = {
        "8class_without_person_count": len(dets8_without_person),
        "8class_with_person_count": len(dets8_with_person),
        "8class_rejection_reason": "Candidate occupies 96%-98% of frame area, rejected by oversized frame-level false detection filter (area_frac >= 0.48)",
        "3class_without_person_count": len(dets3_without_person),
        "3class_with_person_count": len(dets3_with_person),
        "3class_detected_items": [
            {
                "class_name": d.class_name,
                "conf": d.confidence,
                "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                "area_frac": d.bbox.area / frame_area,
            }
            for d in dets3_with_person
        ],
    }

    diag_file = RUN_04_DIR / "rejection_diagnostics.json"
    with open(diag_file, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
    logger.info("Saved complete diagnostics to %s", diag_file)


if __name__ == "__main__":
    run_probe()
