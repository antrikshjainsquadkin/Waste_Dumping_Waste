"""Analyze CCTV video frames with YOLO person and waste detectors.

Runs inference across key frames of all 5 videos to track detections,
confidences, bounding boxes, and check for face detections.
"""

import json
from pathlib import Path
import sys
import cv2
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
DIAG_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "diagnostics"

from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.recognition.face_adapter import FaceRecognitionAdapter

VIDEO_FILES = [
    "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4",  # Primary positive
    "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4",  # Secondary positive
    "WhatsApp Video 2026-11-26 at 16.29.38.mp4",      # Additional handling
    "WhatsApp Video 2026-11-26 at 16.29.37.mp4",      # Negative candidate 1
    "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4",  # Negative candidate 2
]

def analyze_video(vf_name: str, person_det, waste_det, face_adapter):
    vpath = INPUT_DIR / vf_name
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_reports = []
    frame_idx = 0

    annotated_dir = DIAG_DIR / f"{vpath.stem}_annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # Process every 10 frames (~0.33s) or on key transitions
        if frame_idx % 10 == 0:
            ts = frame_idx / max(0.001, fps)
            p_res = person_det.detect(frame)
            w_res = waste_det.detect(frame, person_boxes=[p.bbox for p in p_res])

            # Check faces within person bounding boxes
            faces = []
            for p in p_res:
                px1, py1, px2, py2 = max(0, int(p.bbox.x1)), max(0, int(p.bbox.y1)), min(frame.shape[1], int(p.bbox.x2)), min(frame.shape[0], int(p.bbox.y2))
                if px2 > px1 and py2 > py1:
                    p_crop = frame[py1:py2, px1:px2]
                    emb, face_crop, status, f_box = face_adapter.extract_face(p_crop)
                    if emb is not None:
                        faces.append({
                            "det_score": 1.0,
                            "person_box": [px1, py1, px2, py2],
                        })

            p_info = [{"box": [round(c, 1) for c in (p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2)], "conf": round(p.confidence, 3)} for p in p_res]
            w_info = [{"box": [round(c, 1) for c in (w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2)], "conf": round(w.confidence, 3), "class": w.class_name} for w in w_res]
            f_info = [{"det_score": f["det_score"], "box": f["person_box"]} for f in faces]

            frame_reports.append({
                "frame": frame_idx,
                "timestamp_s": round(ts, 2),
                "persons": p_info,
                "waste": w_info,
                "faces": f_info,
            })

            # Save annotated image for visual confirmation
            ann_frame = frame.copy()
            for p in p_res:
                x1, y1, x2, y2 = [int(v) for v in (p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2)]
                cv2.rectangle(ann_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(ann_frame, f"Person {p.confidence:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

            for w in w_res:
                x1, y1, x2, y2 = [int(v) for v in (w.bbox.x1, w.bbox.y1, w.bbox.x2, w.bbox.y2)]
                cv2.rectangle(ann_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(ann_frame, f"{w.class_name} {w.confidence:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            for f in faces:
                x1, y1, x2, y2 = [int(v) for v in f["person_box"]]
                cv2.putText(ann_frame, f"Face det {f['det_score']:.2f}", (x1, max(15, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cv2.imwrite(str(annotated_dir / f"frame_{frame_idx:04d}_t{ts:05.2f}s.jpg"), ann_frame)

        frame_idx += 1

    cap.release()
    return {
        "filename": vf_name,
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "sampled_frames": len(frame_reports),
        "detections_sample": frame_reports,
    }

def main():
    MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
    MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"

    person_det = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
    waste_det = WasteDetector(MODEL_WASTE_PATH, confidence_threshold=0.25, image_size=416, device="cpu", verify_sha256=True)
    face_adapter = FaceRecognitionAdapter(
        faces_json_path=str(REPO_ROOT / "data" / "faces.json"),
        model_name="buffalo_s",
        similarity_threshold=0.50,
    )

    all_res = {}
    for vf in VIDEO_FILES:
        print(f"\nAnalyzing {vf}...")
        res = analyze_video(vf, person_det, waste_det, face_adapter)
        all_res[vf] = res

        # Summarize detection presence
        frames_with_person = sum(1 for r in res["detections_sample"] if r["persons"])
        frames_with_waste = sum(1 for r in res["detections_sample"] if r["waste"])
        frames_with_faces = sum(1 for r in res["detections_sample"] if r["faces"])
        print(f"  Sampled frames: {res['sampled_frames']}")
        print(f"  Frames with person: {frames_with_person}")
        print(f"  Frames with waste:  {frames_with_waste}")
        print(f"  Frames with faces:  {frames_with_faces}")

    out_file = DIAG_DIR / "stage1_detections_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nAll analysis saved to {out_file}")

if __name__ == "__main__":
    main()
