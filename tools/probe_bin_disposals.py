"""Probe Waste_2, Waste_8 in (3).mp4 and Waste_10 (f=280..310) in (1).mp4."""

import sys
import tempfile
from pathlib import Path
import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

IN_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"


def probe_video(filename: str, target_tracks: set, max_f: int = 999):
    print(f"\n=== PROBING {filename} ===")
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["evidence"]["output_dir"] = str(tmp / "evidence")
        cfg["storage"]["csv_path"] = str(tmp / "events.csv")
        cfg_path = tmp / "settings.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        coord = ApplicationCoordinator(settings_path=cfg_path, zones_path=REPO_ROOT / "config" / "zones.yaml")
        coord.initialize(source_override=str(IN_DIR / filename))

        cap = cv2.VideoCapture(str(IN_DIR / filename))
        fps = cap.get(cv2.CAP_PROP_FPS)
        t0 = 1000.0
        f_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            f_idx += 1
            if f_idx > max_f:
                break
            ts = t0 + (f_idx - 1) / fps
            h, w = frame.shape[:2]

            p_dets = coord.person_detector.detect(frame)
            w_dets = coord.waste_detector.detect(frame, person_boxes=[d.bbox for d in p_dets])
            tp, tw = coord.tracker.update(p_dets, w_dets, f_idx, ts)
            events = coord.association_engine.process_frame(tp, tw, w, h, f_idx, ts)

            p1 = next((p for p in tp if p.track_id == "Person_1"), None)
            for wt in tw:
                if wt.track_id in target_tracks:
                    ioa_p = wt.bbox.ioa(p1.bbox) if p1 else 0.0
                    iou_p = wt.bbox.iou(p1.bbox) if p1 else 0.0
                    rel_y = ((wt.bbox.center[1] - p1.bbox.y1) / p1.bbox.height) if p1 else -1.0
                    m_bin = coord.zones.find_matching_bin(wt.bbox, w, h)
                    if m_bin or events:
                        print(
                            f"  f={f_idx} {wt.track_id} conf={wt.confidence:.4f} ioa={ioa_p:.3f} iou={iou_p:.3f} "
                            f"rel_y={rel_y:.3f} wh=({wt.bbox.width:.1f},{wt.bbox.height:.1f}) bin={m_bin.zone_id if m_bin else None} "
                            f"ev={[e.event_type.value for e in events]}"
                        )

        cap.release()
        coord.camera.close() if coord.camera else None


if __name__ == "__main__":
    probe_video("WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4", {"Waste_2", "Waste_8"}, max_f=260)
    probe_video("WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4", {"Waste_10"}, max_f=315)
