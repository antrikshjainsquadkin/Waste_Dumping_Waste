"""Inspect all 12 events in isolated_run/events.csv, all evidence MP4s, face JPGs, and source videos."""

import csv
import json
from pathlib import Path
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
ISOLATED_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "isolated_run"
EVIDENCE_DIR = ISOLATED_DIR / "evidence"
CSV_PATH = ISOLATED_DIR / "events.csv"
INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"


def inspect_video(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"exists": True, "opened": False, "size_bytes": path.stat().st_size}
    fps = cap.get(cv2.CAP_PROP_FPS)
    prop_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        decoded_frames += 1
    cap.release()
    duration_s = decoded_frames / fps if fps and fps > 0 else 0.0
    return {
        "exists": True,
        "opened": True,
        "size_bytes": path.stat().st_size,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "prop_frames": prop_frames,
        "decoded_frames": decoded_frames,
        "duration_s": round(duration_s, 3),
    }


def main():
    print("=== SOURCE VIDEOS ===")
    for p in sorted(INPUT_DIR.glob("*.mp4")):
        info = inspect_video(p)
        print(f"{p.name}: {info}")

    print("\n=== ISOLATED EVENTS.CSV & EVIDENCE ===")
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Total CSV rows: {len(rows)}")
    for idx, r in enumerate(rows, 1):
        eid = r["event_id"]
        vpath = Path(r["video_evidence_path"]) if r["video_evidence_path"] else None
        fpath = Path(r["face_snapshot_path"]) if r["face_snapshot_path"] else None

        # Also check if files exist on disk by naming convention even if CSV is empty
        expected_v = EVIDENCE_DIR / f"{eid}_evidence.mp4"
        expected_f = EVIDENCE_DIR / f"{eid}_face.jpg"

        v_info = inspect_video(vpath) if vpath else {"exists": False, "disk_check": expected_v.exists()}
        f_info = {
            "csv_has_path": bool(fpath),
            "exists": fpath.exists() if fpath else False,
            "disk_check": expected_f.exists(),
            "size_bytes": fpath.stat().st_size if (fpath and fpath.exists()) else 0,
        }
        if fpath and fpath.exists():
            img = cv2.imread(str(fpath))
            if img is not None:
                f_info["shape"] = img.shape[:2]
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                f_info["laplacian_var"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

        print(f"\n[{idx}] {eid}")
        print(f"  type={r['event_type']} zone={r['ground_zone_id']} waste={r['waste_track_id']}({r['waste_category']}, {r['waste_confidence']})")
        print(f"  person={r['person_track_id']} attr={r['attribution_status']} rec_status={r['recognition_status']} rec_person={r['recognized_person']}")
        print(f"  est_rel={r['estimated_release_time']} confirmed={r['confirmed_at']} notes={r['notes']}")
        print(f"  video: {v_info}")
        print(f"  face:  {f_info}")


if __name__ == "__main__":
    main()
