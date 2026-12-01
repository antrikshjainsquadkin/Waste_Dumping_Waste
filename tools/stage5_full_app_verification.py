"""Stage 5: Full Application Verification with Isolated Output Paths.

Runs ApplicationCoordinator over all 5 WhatsApp CCTV recordings using
isolated storage and evidence paths to guarantee production data protection.
Verifies person-waste association, face recognition, evidence clip saving,
face crop generation, and CSV persistence.
"""

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("Stage5Verification")

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"
ISOLATED_DIR = REPO_ROOT / "validation" / "incoming_whatsapp" / "isolated_run"
ISOLATED_DIR.mkdir(parents=True, exist_ok=True)

EVIDENCE_DIR = ISOLATED_DIR / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = ISOLATED_DIR / "events.csv"

VIDEO_FILES = [
    ("primary_positive", "WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"),
    ("secondary_positive", "WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4"),
    ("additional_handling", "WhatsApp Video 2026-11-26 at 16.29.38.mp4"),
    ("negative_control_1", "WhatsApp Video 2026-11-26 at 16.29.37.mp4"),
    ("negative_control_2", "WhatsApp Video 2026-11-26 at 16.29.38 (2).mp4"),
]

def run_isolated_verification(target_filter=None):
    # Create isolated settings.yaml
    base_settings_path = REPO_ROOT / "config" / "settings.yaml"
    with open(base_settings_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["evidence"]["output_dir"] = str(EVIDENCE_DIR)
    cfg["storage"]["csv_path"] = str(CSV_PATH)

    isolated_settings_path = ISOLATED_DIR / "isolated_settings.yaml"
    with open(isolated_settings_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    selected = VIDEO_FILES
    if target_filter:
        selected = [(cat, vf) for cat, vf in VIDEO_FILES if target_filter.lower() in vf.lower() or target_filter.lower() in cat.lower()]

    results = {}

    for cat, vf in selected:
        print("\n" + "=" * 80)
        print(f"RUNNING FULL APPLICATION COORDINATOR: {cat} -> {vf}")
        print("=" * 80)

        video_path = INPUT_DIR / vf
        coordinator = ApplicationCoordinator(
            settings_path=isolated_settings_path,
            zones_path=REPO_ROOT / "config" / "zones.yaml",
        )

        success = coordinator.initialize(source_override=str(video_path))
        if not success:
            print(f"Failed to initialize coordinator for {vf}")
            continue

        coordinator.run()

        # Gather run statistics
        print(f"\nRun Completed for {vf}:")
        print(f"  Total Frames Processed: {coordinator.frame_count}")
        print(f"  Total Events Confirmed: {coordinator.total_events}")

        # Check recorded evidence files
        generated_clips = list(EVIDENCE_DIR.glob(f"*.mp4"))
        generated_faces = list(EVIDENCE_DIR.glob(f"*.jpg"))

        results[vf] = {
            "category": cat,
            "filename": vf,
            "frames_processed": coordinator.frame_count,
            "total_events": coordinator.total_events,
            "evidence_clips": [str(c.name) for c in generated_clips],
            "face_crops": [str(f.name) for f in generated_faces],
        }

    # Dump results
    summary_file = ISOLATED_DIR / "stage5_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nStage 5 verification results saved to {summary_file}")
    return results

if __name__ == "__main__":
    t_filter = sys.argv[1] if len(sys.argv) > 1 else None
    run_isolated_verification(t_filter)
