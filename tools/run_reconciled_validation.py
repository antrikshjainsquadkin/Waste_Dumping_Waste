"""Re-run full ApplicationCoordinator with isolated_run_v2 paths and verify decoded evidence & face recognition."""

import csv
import json
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.common_types import AttributionStatus, ConfirmedLitterEvent, DisposalEventType, RecognitionStatus
from app.coordination.coordinator import ApplicationCoordinator
from app.recognition.face_adapter import FaceRecognitionAdapter

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
ISO_V2 = INPUT_DIR / "isolated_run_v2"
EVI_V2 = ISO_V2 / "evidence"
CSV_V2 = ISO_V2 / "events.csv"

VIDEO_FILES = [
    ("positive_primary", "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"),
    ("positive_secondary", "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"),
    ("handling_retrieval", "WhatsApp Video 2026-11-26 at 16.29.38.mp4"),
    ("audit_16_29_37", "WhatsApp Video 2026-11-26 at 16.29.37.mp4"),
    ("negative_empty_scene", "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4"),
]


def inspect_mp4(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"exists": True, "opened": False}
    fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        decoded += 1
    cap.release()
    dur = decoded / fps if fps and fps > 0 else 0.0
    return {
        "exists": True,
        "opened": True,
        "size_bytes": path.stat().st_size,
        "fps": round(fps, 3),
        "decoded_frames": decoded,
        "duration_s": round(dur, 3),
    }


def main():
    ISO_V2.mkdir(parents=True, exist_ok=True)
    EVI_V2.mkdir(parents=True, exist_ok=True)
    if CSV_V2.exists():
        CSV_V2.unlink()
    for f in EVI_V2.glob("*"):
        f.unlink()

    with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["evidence"]["output_dir"] = str(EVI_V2)
    cfg["storage"]["csv_path"] = str(CSV_V2)
    cfg_path = ISO_V2 / "isolated_settings.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    run_summary = {}
    for label, vf in VIDEO_FILES:
        print(f"\n=== RUNNING {label}: {vf} ===")
        coord = ApplicationCoordinator(
            settings_path=cfg_path,
            zones_path=REPO_ROOT / "config" / "zones.yaml",
        )
        ok = coord.initialize(source_override=str(INPUT_DIR / vf))
        if not ok:
            print(f"ERROR initializing {vf}")
            continue
        coord.run()
        run_summary[vf] = {
            "label": label,
            "frames_processed": coord.frame_count,
            "total_events": coord.total_events,
        }

    # Inspect CSV & decoded MP4s
    rows = []
    if CSV_V2.exists():
        with open(CSV_V2, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    print(f"\n=== ISOLATED_RUN_V2 SUMMARY: {len(rows)} events ===")
    for i, r in enumerate(rows, 1):
        vp = Path(r["video_evidence_path"]) if r["video_evidence_path"] else None
        fp = Path(r["face_snapshot_path"]) if r["face_snapshot_path"] else None
        vinfo = inspect_mp4(vp) if vp else {"exists": False}
        f_ok = fp.exists() if fp else False
        print(
            f"[{i}] {r['event_id']} | {r['event_type']} | {r['waste_track_id']} | "
            f"attr={r['attribution_status']} | rec={r['recognition_status']} | "
            f"notes={r['notes']} | video={vinfo} | face_exists={f_ok}"
        )

    # Isolated face recognition test with authorized temporary test participant
    print("\n=== ISOLATED FACE RECOGNITION VERIFICATION ===")
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_faces = Path(tmpd) / "faces.json"
        tmp_faces.write_text("{}", encoding="utf-8")
        adapter = FaceRecognitionAdapter(
            faces_json_path=tmp_faces,
            model_name="buffalo_s",
            similarity_threshold=0.50,
            ambiguity_margin=0.03,
            min_det_score=0.35,
            min_face_size_px=30,
            min_sharpness=12.0,
        )
        adapter.initialize()

        # Enroll from frame 150 of 16.29.37.mp4 (clear frontal/3-quarter view)
        cap = cv2.VideoCapture(str(INPUT_DIR / "WhatsApp Video 2026-11-26 at 16.29.37.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
        ret, enroll_frame = cap.read()
        cap.release()
        emb, crop, msg, bbox = adapter.extract_face(enroll_frame)
        print(f"Enrollment extraction: msg={msg}, bbox={bbox}, crop_shape={crop.shape if crop is not None else None}")
        if emb is not None:
            reg_ok, reg_msg = adapter.register_identity("Test_Participant_A", emb)
            print(f"Enrollment result: ok={reg_ok}, msg={reg_msg}")

            # Test against a face crop from (3).mp4 or (1).mp4 (e.g. evt_20261126_173434_0002_face.jpg)
            probe_jpg = INPUT_DIR / "isolated_run" / "evidence" / "evt_20261126_173434_0002_face.jpg"
            probe_img = cv2.imread(str(probe_jpg))
            padded = cv2.copyMakeBorder(probe_img, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            h_p, w_p = padded.shape[:2]
            evt = ConfirmedLitterEvent(
                event_id="evt_face_test_known",
                event_type=DisposalEventType.BIN_DISPOSAL,
                estimated_release_time="2026-11-26T12:00:00Z",
                estimated_release_timestamp=10.0,
                confirmed_at="2026-11-26T12:00:03Z",
                confirmed_timestamp=13.0,
                waste_category="residual",
                waste_confidence=0.8,
                waste_track_id="Waste_1",
                person_track_id="Person_1",
                attribution_status=AttributionStatus.ATTRIBUTED,
            )
            name, sim, status, out_crop = adapter.process_event(
                event=evt,
                frames=[(10.0, padded, 1)],
                person_box=(0, 0, w_p, h_p),
            )
            print(f"Known match test: name={name}, sim={sim:.3f}, status={status.value}, crop_saved={out_crop is not None}")

    summary_out = ISO_V2 / "v2_summary.json"
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)
    print(f"\nSaved summary to {summary_out}")


if __name__ == "__main__":
    main()
