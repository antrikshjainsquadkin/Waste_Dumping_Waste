"""Diagnostic trace of blue bottle vs Waste_10 and decoded MP4 frame alignment in (1).mp4."""

import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.association.association_engine import PersonWasteAssociationEngine
from app.association.zones import ZoneManager
from app.detection.person_detector import PersonDetector
from app.detection.waste_detector import WasteDetector
from app.tracking.tracker import MultiObjectTrackingService

VIDEO_PATH = REPO_ROOT / "validation" / "incoming_whatsapp" / "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"
EVI_MP4 = REPO_ROOT / "validation" / "incoming_whatsapp" / "isolated_run_v2" / "evidence" / "evt_20261126_182644_0001_evidence.mp4"


def match_evidence_frames():
    print("\n=== EVIDENCE MP4 DECODED FRAME ALIGNMENT ===")
    src_cap = cv2.VideoCapture(str(VIDEO_PATH))
    src_fps = src_cap.get(cv2.CAP_PROP_FPS)
    src_frames = []
    while True:
        ret, f = src_cap.read()
        if not ret or f is None:
            break
        src_frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 115)))
    src_cap.release()

    evi_cap = cv2.VideoCapture(str(EVI_MP4))
    evi_fps = evi_cap.get(cv2.CAP_PROP_FPS)
    evi_frames = []
    while True:
        ret, f = evi_cap.read()
        if not ret or f is None:
            break
        evi_frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 115)))
    evi_cap.release()

    def find_best_src_idx(e_gray):
        diffs = [float(np.mean(np.abs(e_gray.astype(np.float32) - s.astype(np.float32)))) for s in src_frames]
        best_i = int(np.argmin(diffs))
        return best_i + 1, diffs[best_i]

    first_idx, first_err = find_best_src_idx(evi_frames[0])
    last_idx, last_err = find_best_src_idx(evi_frames[-1])
    mid_idx, mid_err = find_best_src_idx(evi_frames[len(evi_frames) // 2])

    print(f"Source video: {len(src_frames)} frames @ {src_fps:.3f} FPS ({len(src_frames)/src_fps:.3f}s)")
    print(f"Evidence MP4: {len(evi_frames)} frames @ {evi_fps:.3f} FPS ({len(evi_frames)/evi_fps:.3f}s)")
    print(f"First decoded evidence frame -> source frame {first_idx} (t={(first_idx-1)/src_fps:.3f}s, MAE={first_err:.2f})")
    print(f"Mid   decoded evidence frame -> source frame {mid_idx} (t={(mid_idx-1)/src_fps:.3f}s, MAE={mid_err:.2f})")
    print(f"Last  decoded evidence frame -> source frame {last_idx} (t={(last_idx-1)/src_fps:.3f}s, MAE={last_err:.2f})")


def trace_tracks():
    print("\n=== FRAME-BY-FRAME TRACKING & ZONE TRACE (1).mp4 ===")
    import tempfile
    from app.coordination.coordinator import ApplicationCoordinator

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
        person_det = coord.person_detector
        waste_det = coord.waste_detector
        tracker = coord.tracker
        zm = coord.zones
        engine = coord.association_engine

        cap = cv2.VideoCapture(str(VIDEO_PATH))
        fps = cap.get(cv2.CAP_PROP_FPS)
        t0 = 1000.0
        f_idx = 0

        waste_10_history = []
        bottle_tracks = []

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            f_idx += 1
            ts = t0 + (f_idx - 1) / fps
            v_t = (f_idx - 1) / fps
            h, w = frame.shape[:2]

            p_dets = person_det.detect(frame)
            w_dets = waste_det.detect(frame, person_boxes=[d.bbox for d in p_dets])
            tp, tw = tracker.update(p_dets, w_dets, f_idx, ts)
            events = engine.process_frame(tp, tw, w, h, f_idx, ts)

            for wt in tw:
                cx, cy = wt.bbox.center
                bx, by = (wt.bbox.x1 + wt.bbox.x2) / 2.0, wt.bbox.y2
                ncx, ncy = cx / w, cy / h
                nbx, nby = bx / w, by / h
                m_bin = zm.find_matching_bin(wt.bbox, w, h)
                in_g, g_id = zm.is_in_ground_zone(wt.bbox, w, h)
                z_label = m_bin.zone_id if m_bin else (g_id if in_g else "none")

                traj = engine.get_trajectory(wt.track_id)
                st = traj.state.value if traj else "N/A"
                held_by = traj.last_associated_person if traj else None
                est_rel = (traj.estimated_release_timestamp - t0) if (traj and traj.estimated_release_timestamp) else None

                if wt.track_id == "Waste_10":
                    waste_10_history.append((
                        f_idx, round(v_t, 3), wt.class_name, round(wt.confidence, 4),
                        (round(wt.bbox.x1, 1), round(wt.bbox.y1, 1), round(wt.bbox.x2, 1), round(wt.bbox.y2, 1)),
                        (round(ncx, 3), round(ncy, 3)), (round(nbx, 3), round(nby, 3)),
                        z_label, st, held_by, round(est_rel, 3) if est_rel is not None else None
                    ))

                # Log bottle candidates (recyclable or near open floor x in 0.25..0.58, y > 0.45)
                if (wt.class_name == "recyclable" or (0.25 <= ncx <= 0.58 and 0.45 <= ncy <= 0.95)) and f_idx >= 150:
                    bottle_tracks.append((
                        f_idx, round(v_t, 3), wt.track_id, wt.class_name, round(wt.confidence, 4),
                        (round(ncx, 3), round(ncy, 3)), (round(nbx, 3), round(nby, 3)),
                        z_label, st, held_by, round(est_rel, 3) if est_rel is not None else None
                    ))

            for ev in events:
                print(f"[EVENT @ f={f_idx} v_t={v_t:.3f}s] {ev.event_id} {ev.event_type.value} track={ev.waste_track_id} zone={ev.ground_zone_id} est_rel={ev.estimated_release_timestamp-t0:.3f}s conf_ts={ev.confirmed_timestamp-t0:.3f}s")

        cap.release()
        coord.camera.close() if coord.camera else None

        print(f"\n--- Waste_10 Full History ({len(waste_10_history)} frames) ---")
        for row in waste_10_history:
            print(" ", row)

        print(f"\n--- Open-Ground Bottle Region Tracks (f>=150, every 10th or state change) ---")
        prev_state = {}
        for row in bottle_tracks:
            tid, st = row[2], row[8]
            if row[0] % 10 == 0 or prev_state.get(tid) != st:
                print(" ", row)
                prev_state[tid] = st


if __name__ == "__main__":
    trace_tracks()
