"""Audit Waste_10 across frames 204-300 in (1).mp4 to see why it fired at frame 283."""

import sys
import tempfile
from pathlib import Path
import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

VIDEO_PATH = REPO_ROOT / "validation" / "incoming_whatsapp" / "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"
OUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "diagnostics" / "waste10_bottle_probe"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
        coord.initialize(source_override=str(VIDEO_PATH))

        cap = cv2.VideoCapture(str(VIDEO_PATH))
        fps = cap.get(cv2.CAP_PROP_FPS)
        t0 = 1000.0
        f_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            f_idx += 1
            if f_idx > 305:
                break
            ts = t0 + (f_idx - 1) / fps
            v_t = (f_idx - 1) / fps
            h, w = frame.shape[:2]

            p_dets = coord.person_detector.detect(frame)
            w_dets = coord.waste_detector.detect(frame, person_boxes=[d.bbox for d in p_dets])
            tp, tw = coord.tracker.update(p_dets, w_dets, f_idx, ts)
            events = coord.association_engine.process_frame(tp, tw, w, h, f_idx, ts)

            p1 = next((p for p in tp if p.track_id == "Person_1"), None)
            w10 = next((wt for wt in tw if wt.track_id == "Waste_10"), None)

            if w10 and 204 <= f_idx <= 300:
                ioa_p = w10.bbox.ioa(p1.bbox) if p1 else 0.0
                iou_p = w10.bbox.iou(p1.bbox) if p1 else 0.0
                rel_x = ((w10.bbox.center[0] - p1.bbox.x1) / p1.bbox.width) if p1 else -1.0
                rel_y = ((w10.bbox.center[1] - p1.bbox.y1) / p1.bbox.height) if p1 else -1.0
                m_bin = coord.zones.find_matching_bin(w10.bbox, w, h)
                traj = coord.association_engine.get_trajectory("Waste_10")
                if f_idx in {215, 250, 270, 280, 281, 282, 283, 284, 285, 290, 300} or events:
                    print(
                        f"f={f_idx} t={v_t:.3f}s conf={w10.confidence:.4f} ioa={ioa_p:.3f} iou={iou_p:.3f} "
                        f"rel=({rel_x:.3f},{rel_y:.3f}) bin={m_bin.zone_id if m_bin else None} "
                        f"state={traj.state.value if traj else None} ev={[e.event_type.value for e in events]}"
                    )
                if f_idx == 283:
                    vis = frame.copy()
                    if p1:
                        cv2.rectangle(vis, (int(p1.bbox.x1), int(p1.bbox.y1)), (int(p1.bbox.x2), int(p1.bbox.y2)), (255, 0, 0), 2)
                    cv2.rectangle(vis, (int(w10.bbox.x1), int(w10.bbox.y1)), (int(w10.bbox.x2), int(w10.bbox.y2)), (0, 0, 255), 2)
                    cv2.putText(vis, f"Waste_10 {w10.confidence:.2f}", (int(w10.bbox.x1), int(w10.bbox.y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    cv2.imwrite(str(OUT_DIR / "waste10_f283.jpg"), vis)

        cap.release()
        coord.camera.close() if coord.camera else None


if __name__ == "__main__":
    main()
