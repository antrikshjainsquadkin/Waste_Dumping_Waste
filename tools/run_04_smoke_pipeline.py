"""End-to-End Isolated Pipeline Verification for Run 04.

Executes ApplicationCoordinator on a real-world non-black Pexels video clip
using isolated run_04 paths for CSV, evidence, and faces.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import time
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.coordination.coordinator import ApplicationCoordinator

RUN_04_DIR = PROJECT_ROOT / "validation" / "real_world_test_8class" / "run_04"
EVIDENCE_DIR = RUN_04_DIR / "evidence"
RUN_04_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# Copy faces.json
SRC_FACES = PROJECT_ROOT / "data" / "faces.json"
DEST_FACES = RUN_04_DIR / "faces.json"
if SRC_FACES.is_file():
    shutil.copy(SRC_FACES, DEST_FACES)

# Load base settings and override paths
with open(PROJECT_ROOT / "config" / "settings.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg["storage"]["csv_path"] = str(RUN_04_DIR / "events.csv")
cfg["evidence"]["output_dir"] = str(EVIDENCE_DIR)
cfg["recognition"]["faces_json_path"] = str(DEST_FACES)
cfg["system"]["num_threads"] = 2  # Low RAM stability

TEST_SETTINGS_PATH = RUN_04_DIR / "settings.test.yaml"
with open(TEST_SETTINGS_PATH, "w", encoding="utf-8") as f:
    yaml.dump(cfg, f, default_flow_style=False)

VIDEO_FIXTURE = PROJECT_ROOT / "validation" / "P10_1" / "external" / "pexels" / "5698059-hd_1920_1080_30fps.mp4"
RUN_LOG_PATH = RUN_04_DIR / "pipeline_smoke_run.log"

# Setup logging to file and console
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
    handlers=[
        logging.FileHandler(str(RUN_LOG_PATH), mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("PipelineSmokeRun04")


def run_smoke():
    logger.info("Initializing ApplicationCoordinator with isolated test settings: %s", TEST_SETTINGS_PATH)
    coordinator = ApplicationCoordinator(
        settings_path=TEST_SETTINGS_PATH,
        zones_path=PROJECT_ROOT / "config" / "zones.yaml",
    )

    source_path = str(VIDEO_FIXTURE)
    assert Path(source_path).is_file(), f"Video fixture missing: {source_path}"
    logger.info("Using real-world video fixture: %s", source_path)

    init_ok = coordinator.initialize(source_override=source_path)
    if not init_ok:
        logger.error("Coordinator initialization failed!")
        return 1

    t0 = time.perf_counter()
    logger.info("Running 30 frames of end-to-end pipeline...")
    coordinator.run(max_frames=30)
    t_tot = time.perf_counter() - t0

    fps = coordinator.frame_count / t_tot if t_tot > 0 else 0.0
    logger.info(
        "Run 04 Pipeline Complete: %d frames processed in %.2fs (Average FPS: %.2f, Events: %d, Records: %d)",
        coordinator.frame_count,
        t_tot,
        fps,
        coordinator.total_events,
        coordinator.storage.total_records,
    )
    logger.info("Rejection statistics: %s", coordinator.waste_detector.get_rejection_stats())
    return 0


if __name__ == "__main__":
    sys.exit(run_smoke())
