"""Detailed analysis of the event mechanics across the 5 WhatsApp recordings.

Reads the isolated events.csv, correlates each event with the video frame number,
waste trajectory, person holding duration, separation timestamp, and zone.
"""

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "validation" / "incoming_whatsapp" / "isolated_run" / "events.csv"

events = []
with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        events.append(row)

print("=" * 100)
print(f"ANALYSIS OF ALL {len(events)} CONFIRMED EVENTS ACROSS WHATSAPP CCTV RUNS")
print("=" * 100)

for idx, ev in enumerate(events, 1):
    ev_id = ev["event_id"]
    ev_type = ev["event_type"]
    w_id = ev["waste_track_id"]
    w_cat = ev["waste_category"]
    w_conf = ev["waste_confidence"]
    p_id = ev["person_track_id"]
    rec_p = ev["recognized_person"]
    attr_s = ev["attribution_status"]
    rec_s = ev["recognition_status"]
    zone = ev["ground_zone_id"]
    notes = ev["notes"]
    vid_ev = ev["video_evidence_path"]
    face_ev = ev["face_snapshot_path"]
    lat_ms = ev["processing_latency_ms"]

    has_vid = bool(vid_ev and Path(vid_ev).is_file())
    has_face = bool(face_ev and Path(face_ev).is_file())
    vid_size = Path(vid_ev).stat().st_size if has_vid else 0
    face_size = Path(face_ev).stat().st_size if has_face else 0

    print(f"Event #{idx:02d}: {ev_id} | Type: {ev_type:<21} | Zone: {zone:<19} | {notes}")
    print(f"  Waste: {w_id} ({w_cat}, conf={float(w_conf):.2f}) | Person: {p_id} ({attr_s}) | Face: {rec_p} ({rec_s})")
    print(f"  Evidence Video: {'YES (' + str(vid_size) + ' B)' if has_vid else 'NO'} | Face Snapshot: {'YES (' + str(face_size) + ' B)' if has_face else 'NO'} | Latency: {float(lat_ms):.1f} ms")
    print("-" * 100)
