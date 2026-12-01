"""Probe Waste_10 crop/overlap and exact speed/anchor_disp at all 7 Waste_14 reset timestamps."""

import math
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

        reset_frames = {269, 270, 275, 276, 290, 293, 295, 301, 302, 322, 323, 328, 329, 331, 332}
        prev_c14 = None
        prev_t14 = None
        anchor14 = None

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            f_idx += 1
            ts = t0 + (f_idx - 1) / fps
            v_t = (f_idx - 1) / fps
            h, w = frame.shape[:2]

            p_dets = coord.person_detector.detect(frame)
            w_dets = coord.waste_detector.detect(frame, person_boxes=[d.bbox for d in p_dets])
            tp, tw = coord.tracker.update(p_dets, w_dets, f_idx, ts)
            coord.association_engine.process_frame(tp, tw, w, h, f_idx, ts)

            p1 = next((p for p in tp if p.track_id == "Person_1"), None)

            for wt in tw:
                if wt.track_id == "Waste_10" and f_idx in {204, 208, 210, 212, 215}:
                    ioa_p = wt.bbox.ioa(p1.bbox) if p1 else 0.0
                    iou_p = wt.bbox.iou(p1.bbox) if p1 else 0.0
                    p_rel_y = ((wt.bbox.center[1] - p1.bbox.y1) / p1.bbox.height) if p1 else -1.0
                    p_rel_x = ((wt.bbox.center[0] - p1.bbox.x1) / p1.bbox.width) if p1 else -1.0
                    print(
                        f"[Waste_10 f={f_idx} t={v_t:.3f}s] conf={wt.confidence:.4f} box=({wt.bbox.x1:.1f},{wt.bbox.y1:.1f},{wt.bbox.x2:.1f},{wt.bbox.y2:.1f}) "
                        f"ioa_person={ioa_p:.3f} iou_person={iou_p:.3f} rel_xy_in_person=({p_rel_x:.3f},{p_rel_y:.3f})"
                    )
                    if f_idx in {204, 210, 215}:
                        vis = frame.copy()
                        if p1:
                            cv2.rectangle(vis, (int(p1.bbox.x1), int(p1.bbox.y1)), (int(p1.bbox.x2), int(p1.bbox.y2)), (255, 0, 0), 2)
                        cv2.rectangle(vis, (int(wt.bbox.x1), int(wt.bbox.y1)), (int(wt.bbox.x2), int(wt.bbox.y2)), (0, 0, 255), 2)
                        cv2.putText(vis, f"Waste_10 {wt.confidence:.2f}", (int(wt.bbox.x1), int(wt.bbox.y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        cv2.imwrite(str(OUT_DIR / f"waste10_f{f_idx}.jpg"), vis)

                if wt.track_id == "Waste_14" and f_idx >= 260:
                    traj = coord.association_engine.get_trajectory("Waste_14")
                    cx, cy = wt.bbox.center
                    dt = (ts - prev_t14) if prev_t14 is not None else 0.0
                    step = math.hypot(cx - prev_c14[0], cy - prev_c14[1]) if prev_c14 is not None else 0.0
                    spd = step / max(0.001, dt) if dt > 0 else 0.0
                    if anchor14 is None:
                        anchor14 = (cx, cy)
                    anc_d = math.hypot(cx - anchor14[0], cy - anchor14[1])
                    if f_idx in reset_frames or spd >= 25.0 or anc_d >= 25.0:
                        print(
                            f"[Waste_14 f={f_idx} t={v_t:.3f}s] dt={dt:.3f}s step={step:.2f}px speed={spd:.2f}px/s anchor_disp={anc_d:.2f}px "
                            f"state={traj.state.value if traj else 'N/A'} center=({cx:.1f},{cy:.1f}) wh=({wt.bbox.width:.1f},{wt.bbox.height:.1f})"
                        )
                    if spd >= 25.0 or anc_d >= 25.0:
                        anchor14 = (cx, cy)
                    prev_c14 = (cx, cy)
                    prev_t14 = ts

        cap.release()
        coord.camera.close() if coord.camera else None


if __name__ == "__main__":
    main()
