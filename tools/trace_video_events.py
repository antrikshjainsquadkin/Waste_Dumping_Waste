"""Run the full application pipeline on all 5 WhatsApp CCTV recordings.

Traces PersonDetector, WasteDetector, ByteTrack MultiObjectTrackingService,
ZoneManager, and PersonWasteAssociationEngine across every single frame.
Logs tracking IDs, holding states, separation, ground contact, stationary frames,
and confirms disposal events.
"""

import json
import logging
from pathlib import Path
import sys
import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.recognition.face_adapter import FaceRecognitionAdapter
from app.tracking.tracker import MultiObjectTrackingService

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
DIAG_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "pipeline_eval"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = [
    ("primary_positive", "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"),
    ("secondary_positive", "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"),
    ("additional_handling", "WhatsApp Video 2026-11-26 at 16.29.38.mp4"),
    ("negative_control_1", "WhatsApp Video 2026-11-26 at 16.29.37.mp4"),
    ("negative_control_2", "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4"),
]

def evaluate_clip(category: str, filename: str, person_det, waste_det, zones, face_adapter):
    vpath = INPUT_DIR / filename
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize fresh tracker and association engine for this clip
    tracker = MultiObjectTrackingService(high_thresh=0.30, low_thresh=0.10, match_thresh=0.80, track_buffer=30)
    assoc_engine = PersonWasteAssociationEngine(
        zone_manager=zones,
        holding_max_distance_px=160.0,
        holding_iou_threshold=0.05,
        min_holding_frames=2,
        separation_distance_delta_px=20.0,
        stationary_duration_seconds=3.0,
        event_cooldown_seconds=4.0,
        ambiguity_margin_px=35.0,
    )

    frame_idx = 0
    frame_buffer = []  # rolling buffer of (timestamp, frame, frame_idx)
    all_events = []
    tracking_timeline = []

    print(f"\n=======================================================")
    print(f"EVALUATING: {category} -> {filename}")
    print(f"Res: {width}x{height} | FPS: {fps:.2f} | Frames: {total_frames}")
    print(f"=======================================================")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp = frame_idx / fps
        frame_buffer.append((timestamp, frame.copy(), frame_idx))
        if len(frame_buffer) > int(fps * 12):  # 12 seconds buffer
            frame_buffer.pop(0)

        # 1. Detection
        p_res = person_det.detect(frame)
        w_res = waste_det.detect(frame, person_boxes=[p.bbox for p in p_res])

        # 2. Tracking
        tr_p, tr_w = tracker.update(p_res, w_res, frame_idx, timestamp)

        # 3. Association
        events = assoc_engine.process_frame(tr_p, tr_w, width, height, frame_idx, timestamp)

        # Check tracking states for logging
        active_w_states = {}
        for w in tr_w:
            traj = assoc_engine.get_trajectory(w.track_id)
            if traj:
                active_w_states[w.track_id] = {
                    "state": traj.state.value if hasattr(traj.state, "value") else str(traj.state),
                    "held_frames": dict(traj.person_held_frames),
                    "is_pre_existing": traj.is_pre_existing_litter,
                    "stationary_time": round(timestamp - traj.stationary_start_timestamp, 2) if traj.stationary_start_timestamp else 0.0,
                    "event_emitted": traj.event_emitted,
                }

        if events:
            for ev in events:
                print(f"  >>> EVENT CONFIRMED at frame {frame_idx} (t={timestamp:.2f}s): {ev.event_type.value} | EventID={ev.event_id} | Waste={ev.waste_track_id} ({ev.waste_category}, conf={ev.waste_confidence:.2f}) | Person={ev.person_track_id} ({ev.attribution_status.value})")
                
                # Execute Face Recognition on the event
                # Look up person history from tracker
                p_hist = None
                p_box = None
                if ev.person_track_id:
                    matched_p = next((p for p in tr_p if p.track_id == ev.person_track_id), None)
                    if matched_p:
                        p_box = (matched_p.bbox.x1, matched_p.bbox.y1, matched_p.bbox.x2, matched_p.bbox.y2)

                recognized_name, similarity, rec_status, face_crop = face_adapter.process_event(
                    event=ev,
                    frames=frame_buffer,
                    person_box=p_box,
                    person_history=None,
                )
                print(f"      Face Recognition: name={recognized_name}, sim={similarity:.3f}, status={rec_status.value}, crop_saved={face_crop is not None}")

                all_events.append({
                    "event_id": ev.event_id,
                    "frame_idx": frame_idx,
                    "timestamp_s": round(timestamp, 2),
                    "event_type": ev.event_type.value,
                    "waste_track_id": ev.waste_track_id,
                    "waste_category": ev.waste_category,
                    "waste_confidence": round(ev.waste_confidence, 3),
                    "person_track_id": ev.person_track_id,
                    "attribution_status": ev.attribution_status.value,
                    "recognized_person": recognized_name,
                    "recognition_status": rec_status.value,
                    "similarity": round(similarity, 3),
                    "face_crop_obtained": face_crop is not None,
                })

        # Log timeline sample every 15 frames (~0.5s)
        if frame_idx % 15 == 0:
            tracking_timeline.append({
                "frame": frame_idx,
                "timestamp_s": round(timestamp, 2),
                "persons_count": len(tr_p),
                "waste_count": len(tr_w),
                "person_ids": [p.track_id for p in tr_p],
                "waste_states": active_w_states,
            })

        frame_idx += 1

    cap.release()

    # Final summary for this clip
    print(f"Summary for {filename}:")
    print(f"  Total Frames Processed: {frame_idx}")
    print(f"  Confirmed Events: {len(all_events)}")
    for ev in all_events:
        print(f"    - {ev['event_id']} ({ev['event_type']}) at t={ev['timestamp_s']}s | Person={ev['person_track_id']} ({ev['recognized_person']})")

    return {
        "category": category,
        "filename": filename,
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "duration_seconds": round(total_frames / fps, 2),
        "confirmed_events_count": len(all_events),
        "events": all_events,
        "timeline_sample": tracking_timeline,
    }

def main():
    MODEL_WASTE_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
    MODEL_PERSON_PATH = REPO_ROOT / "models" / "person" / "person_detector.pt"

    person_det = PersonDetector(MODEL_PERSON_PATH, confidence_threshold=0.35, image_size=416, device="cpu")
    waste_det = WasteDetector(MODEL_WASTE_PATH, confidence_threshold=0.25, image_size=416, device="cpu", verify_sha256=True)
    zones = ZoneManager(REPO_ROOT / "config" / "zones.yaml")
    face_adapter = FaceRecognitionAdapter(
        faces_json_path=str(REPO_ROOT / "data" / "faces.json"),
        model_name="buffalo_s",
        similarity_threshold=0.50,
    )

    selected_files = VIDEO_FILES
    if len(sys.argv) > 1:
        target = sys.argv[1]
        selected_files = [(cat, vf) for cat, vf in VIDEO_FILES if target.lower() in vf.lower() or target.lower() in cat.lower()]

    all_results = {}
    for cat, vf in selected_files:
        res = evaluate_clip(cat, vf, person_det, waste_det, zones, face_adapter)
        all_results[vf] = res

    out_file = DIAG_DIR / "whatsapp_pipeline_evaluation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n=======================================================")
    print(f"COMPLETE PIPELINE EVALUATION SAVED TO {out_file}")
    print(f"=======================================================")

if __name__ == "__main__":
    main()
