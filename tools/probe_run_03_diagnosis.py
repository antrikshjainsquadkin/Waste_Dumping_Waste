"""Diagnostic Probe for Run 03: Raw inference, coordinate analysis, filter trace, and bottleneck profiling."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
torch.set_num_threads(2)
from ultralytics import YOLO

# Add repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.common_types import BoundingBox
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector

RUN_03_DIR = Path("validation/real_world_test_8class/run_03")
RUN_03_DIR.mkdir(parents=True, exist_ok=True)

RAW_IMG_PATH = Path("validation/real_world_test_8class/run_02/webcam_raw.jpg")
MODEL_8CLASS_PATH = Path("models/waste/waste_detection_yolo11m_8class.pt")
MODEL_PERSON_PATH = Path("models/person/person_detector.pt")

def probe():
    print(f"[PROBE] Loading test image: {RAW_IMG_PATH}")
    img = cv2.imread(str(RAW_IMG_PATH))
    if img is None:
        print("[PROBE ERROR] Could not load image")
        return
    h, w = img.shape[:2]
    frame_area = float(h * w)
    print(f"[PROBE] Image shape: {w}x{h}, total area: {frame_area} px^2")

    # Copy raw image to run_03 for evidence tracking
    cv2.imwrite(str(RUN_03_DIR / "webcam_raw_copy.jpg"), img)

    # 1. Load models
    print(f"[PROBE] Loading YOLO11m 8-class waste model: {MODEL_8CLASS_PATH}")
    waste_model = YOLO(str(MODEL_8CLASS_PATH))
    print(f"[PROBE] Model classes: {waste_model.names}")

    print(f"[PROBE] Loading Person detector: {MODEL_PERSON_PATH}")
    person_detector = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416)
    person_dets = person_detector.detect(img)
    print(f"[PROBE] Detected {len(person_dets)} person(s):")
    for idx, p in enumerate(person_dets):
        print(f"  Person #{idx+1}: conf={p.confidence:.4f}, bbox=({p.bbox.x1:.1f}, {p.bbox.y1:.1f}, {p.bbox.x2:.1f}, {p.bbox.y2:.1f}), w={p.bbox.width:.1f}, h={p.bbox.height:.1f}, area={p.bbox.area:.1f} ({p.bbox.area/frame_area*100:.1f}%)")

    # 2. Raw inference at imgsz=416 and imgsz=640 with low conf (0.01) to inspect all candidates
    diagnostics = {}
    for imgsz in [416, 640]:
        print(f"\n--- [PROBE] Raw YOLO predict at imgsz={imgsz}, conf=0.01 ---")
        t0 = time.perf_counter()
        results = waste_model.predict(source=img, conf=0.01, imgsz=imgsz, device="cpu", verbose=False)
        lat = (time.perf_counter() - t0) * 1000
        print(f"Inference latency ({imgsz}x{imgsz}): {lat:.2f} ms")

        boxes = results[0].boxes
        annotated = img.copy()

        # Draw person boxes in BLUE
        for p in person_dets:
            cv2.rectangle(annotated, (int(p.bbox.x1), int(p.bbox.y1)), (int(p.bbox.x2), int(p.bbox.y2)), (255, 0, 0), 2)
            cv2.putText(annotated, f"Person {p.confidence:.2f}", (int(p.bbox.x1), int(p.bbox.y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        cand_list = []
        if boxes is not None and len(boxes) > 0:
            print(f"Total raw candidates found (conf >= 0.01): {len(boxes)}")
            for b in boxes:
                cls_id = int(b.cls.cpu().numpy()[0])
                conf = float(b.conf.cpu().numpy()[0])
                xyxy = b.xyxy.cpu().numpy()[0]
                bx1, by1, bx2, by2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                bw = bx2 - bx1
                bh = by2 - by1
                barea = bw * bh
                frac = barea / frame_area
                cname = waste_model.names.get(cls_id, f"cls_{cls_id}")

                cand_list.append({
                    "cls_id": cls_id,
                    "class_name": cname,
                    "confidence": conf,
                    "x1": bx1, "y1": by1, "x2": bx2, "y2": by2,
                    "w": bw, "h": bh,
                    "area": barea,
                    "area_frac": frac,
                })

                print(f"  [{cname}] conf={conf:.4f}, box=({bx1:.1f}, {by1:.1f}, {bx2:.1f}, {by2:.1f}), w={bw:.1f}, h={bh:.1f}, area={barea:.1f} ({frac*100:.1f}%)")

                # Draw on annotated image
                color = (0, 255, 0) if cname == "plastic" else (0, 165, 255)
                cv2.rectangle(annotated, (int(bx1), int(by1)), (int(bx2), int(by2)), color, 2)
                cv2.putText(annotated, f"{cname} {conf:.3f} ({frac*100:.1f}%)", (int(bx1)+5, int(by1)+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        out_annotated_path = RUN_03_DIR / f"raw_predict_{imgsz}.jpg"
        cv2.imwrite(str(out_annotated_path), annotated)
        print(f"Saved annotated image: {out_annotated_path}")

        diagnostics[f"imgsz_{imgsz}"] = {
            "latency_ms": lat,
            "candidates": cand_list,
        }

    # 3. Test through WasteDetector.detect() with full debug logging
    print("\n--- [PROBE] Testing WasteDetector with person_boxes ---")
    detector = WasteDetector(MODEL_8CLASS_PATH, confidence_threshold=0.25, image_size=416, device="cpu")
    person_boxes = [p.bbox for p in person_dets]
    waste_dets = detector.detect(img, person_boxes=person_boxes)
    print(f"WasteDetector output count: {len(waste_dets)}")
    for wd in waste_dets:
        print(f"  Output: {wd.class_name} ({wd.confidence:.4f}) at {wd.bbox}")

    # Save JSON diagnostics
    diag_path = RUN_03_DIR / "probe_diagnostics.json"
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\n[PROBE] Wrote diagnostics to {diag_path}")

if __name__ == "__main__":
    probe()
