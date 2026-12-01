"""Reprocess all 5 WhatsApp CCTV clips into isolated_run_v3 for post-fix verification."""

import csv
import json
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
ISO_V3 = INPUT_DIR / "isolated_run_v3"
EVI_V3 = ISO_V3 / "evidence"
CSV_V3 = ISO_V3 / "events.csv"

VIDEO_FILES = [
    ("positive_primary", "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"),
    ("positive_secondary", "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"),
    ("handling_retrieval", "WhatsApp Video 2026-11-26 at 16.29.38.mp4"),
    ("negative_walk_past", "WhatsApp Video 2026-11-26 at 16.29.37.mp4"),
    ("negative_empty_scene", "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4"),
]


def main():
    ISO_V3.mkdir(parents=True, exist_ok=True)
    EVI_V3.mkdir(parents=True, exist_ok=True)
    if CSV_V3.exists():
        CSV_V3.unlink()
    for f in EVI_V3.glob("*"):
        f.unlink()

    with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["evidence"]["output_dir"] = str(EVI_V3)
    cfg["storage"]["csv_path"] = str(CSV_V3)
    cfg_path = ISO_V3 / "isolated_settings.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    summary = {}
    for label, vf in VIDEO_FILES:
        coord = ApplicationCoordinator(
            settings_path=cfg_path,
            zones_path=REPO_ROOT / "config" / "zones.yaml",
        )
        ok = coord.initialize(source_override=str(INPUT_DIR / vf))
        if not ok:
            summary[vf] = {"label": label, "error": "init_failed"}
            continue
        coord.run()
        summary[vf] = {
            "label": label,
            "frames_processed": coord.frame_count,
            "total_events": coord.total_events,
        }
        print(f"[DONE] {vf}: frames={coord.frame_count}, events={coord.total_events}")

    with open(ISO_V3 / "v3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if CSV_V3.exists():
        with open(CSV_V3, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"\nTotal CSV rows in isolated_run_v3: {len(rows)}")
        for r in rows:
            print(f"  {r['event_id']} | {r['event_type']} | {r['waste_track_id']} | conf={r['waste_confidence']} | {r['recognition_status']} | {r['notes']}")


if __name__ == "__main__":
    main()
