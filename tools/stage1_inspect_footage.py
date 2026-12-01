"""Stage 1: Detailed Video Metadata & Visual Inspection Script.

Inspects all 5 WhatsApp CCTV recordings, extracts duration, resolution, fps,
orientation, frame counts, and saves diagnostic keyframes for visual inspection.
"""

import json
from pathlib import Path
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
DIAG_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "diagnostics"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_FILES = [
    "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4",  # Primary positive
    "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4",  # Secondary positive
    "WhatsApp Video 2026-11-26 at 16.29.38.mp4",      # Additional handling
    "WhatsApp Video 2026-11-26 at 16.29.37.mp4",      # Negative candidate 1
    "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4",  # Negative candidate 2
]

def inspect_video(filename: str):
    vpath = INPUT_DIR / filename
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return {"filename": filename, "error": "Failed to open video file"}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / max(0.001, fps)
    orientation = "landscape" if width >= height else "portrait"

    # Test decoding of all frames
    decoded_frames = 0
    corrupt_frames = 0
    keyframes = []

    sub_dir = DIAG_DIR / vpath.stem
    sub_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        decoded_frames += 1

        # Save keyframe every 0.5s or at 10%, 25%, 50%, 75%, 90%
        if idx % max(1, int(fps * 0.5)) == 0 or idx == total_frames - 1:
            kf_path = sub_dir / f"frame_{idx:04d}_t{idx/max(0.001, fps):05.2f}s.jpg"
            cv2.imwrite(str(kf_path), frame)
            keyframes.append({
                "frame_idx": idx,
                "timestamp_s": round(idx / max(0.001, fps), 2),
                "path": str(kf_path.relative_to(REPO_ROOT)),
            })
        idx += 1

    cap.release()

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "decoded_frames": decoded_frames,
        "duration_seconds": round(duration_s, 2),
        "orientation": orientation,
        "decoding_success": decoded_frames == total_frames,
        "saved_keyframes_count": len(keyframes),
        "keyframes": keyframes,
    }

def main():
    results = {}
    for vf in VIDEO_FILES:
        res = inspect_video(vf)
        results[vf] = res
        print(f"[{vf}]")
        print(f"  Res: {res['width']}x{res['height']} ({res['orientation']}) | FPS: {res['fps']} | Frames: {res['total_frames']} ({res['duration_seconds']}s) | Decoded: {res['decoded_frames']}")

    out_file = DIAG_DIR / "stage1_metadata.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetadata saved to {out_file}")

if __name__ == "__main__":
    main()
