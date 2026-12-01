"""Reprocess all 5 WhatsApp CCTV clips in isolated_open_ground_v5 (OPEN_GROUND_LITTERING only)."""

import csv
import json
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
ISO_V5 = INPUT_DIR / "isolated_open_ground_v5"
EVI_V5 = ISO_V5 / "evidence"
CSV_V5 = ISO_V5 / "events.csv"

VIDEO_FILES = [
    ("clip_3_drop", "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"),
    ("clip_1_bottle", "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"),
    ("clip_0_retrieval", "WhatsApp Video 2026-11-26 at 16.29.38.mp4"),
    ("negative_walk_past", "WhatsApp Video 2026-11-26 at 16.29.37.mp4"),
    ("negative_empty_scene", "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4"),
]


def main():
    ISO_V5.mkdir(parents=True, exist_ok=True)
    EVI_V5.mkdir(parents=True, exist_ok=True)
    if CSV_V5.exists():
        CSV_V5.unlink()
    for f in EVI_V5.glob("*"):
        f.unlink()

    with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["evidence"]["output_dir"] = str(EVI_V5)
    cfg["storage"]["csv_path"] = str(CSV_V5)
    cfg_path = ISO_V5 / "isolated_settings.yaml"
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
            "emit_bin_disposal": coord.association_engine.emit_bin_disposal,
        }
        print(f"[DONE] {vf}: frames={coord.frame_count}, events={coord.total_events}")

    with open(ISO_V5 / "v5_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if CSV_V5.exists():
        with open(CSV_V5, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"\nTotal CSV rows in isolated_open_ground_v5: {len(rows)}")
        for r in rows:
            print(f"  {r['event_id']} | {r['event_type']} | {r['waste_track_id']} | conf={r['waste_confidence']} | {r['recognition_status']} | {r['notes']}")


if __name__ == "__main__":
    main()
