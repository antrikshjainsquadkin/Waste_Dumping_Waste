"""Trace exact association engine logs on (1).mp4 and .mp4 with video-time timestamps."""

import logging
import sys
import tempfile
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

from app.coordination.coordinator import ApplicationCoordinator

INPUT_DIR = REPO_ROOT / "validation" / "incoming_whatsapp"


def trace_clip(filename: str):
    print("\n" + "=" * 80)
    print(f"TRACING: {filename}")
    print("=" * 80)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        with open(REPO_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["evidence"]["output_dir"] = str(tmp / "evidence")
        cfg["storage"]["csv_path"] = str(tmp / "events.csv")
        cfg_path = tmp / "settings.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        coord = ApplicationCoordinator(
            settings_path=cfg_path,
            zones_path=REPO_ROOT / "config" / "zones.yaml",
        )
        coord.initialize(source_override=str(INPUT_DIR / filename))
        coord.run()


if __name__ == "__main__":
    trace_clip("WhatsApp Video 2026-11-26 at 16.29.38 (1).mp4")
    trace_clip("WhatsApp Video 2026-11-26 at 16.29.38.mp4")
