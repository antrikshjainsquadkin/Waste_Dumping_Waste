"""Isolated smoke test for ApplicationCoordinator with 8-class waste detector."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from app.coordination.coordinator import ApplicationCoordinator

def main():
    print("[SMOKE TEST] Initializing ApplicationCoordinator smoke test...")
    # Read base config
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    temp_dir = tempfile.mkdtemp(prefix="smoke_8class_")
    try:
        temp_csv = Path(temp_dir) / "events.csv"
        temp_evidence = Path(temp_dir) / "evidence"
        temp_evidence.mkdir(parents=True, exist_ok=True)

        cfg["storage"]["csv_path"] = str(temp_csv)
        cfg["evidence"]["output_dir"] = str(temp_evidence)

        temp_cfg_path = Path(temp_dir) / "settings.yaml"
        with open(temp_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        coordinator = ApplicationCoordinator(settings_path=temp_cfg_path)
        initialized = coordinator.initialize(source_override="data/test_clip.mp4")
        if not initialized:
            print("[SMOKE TEST ERROR] Failed to initialize coordinator")
            return 1

        print(f"[SMOKE TEST] Waste Detector Model Path: {coordinator.waste_detector.model_path}")
        print(f"[SMOKE TEST] Waste Detector Task: {coordinator.waste_detector.task}")
        print(f"[SMOKE TEST] Waste Detector Classes ({len(coordinator.waste_detector.class_names)}): {coordinator.waste_detector.class_names}")

        assert len(coordinator.waste_detector.class_names) == 8, "Expected 8 classes"
        assert coordinator.waste_detector.task == "detect", "Expected detect task"

        # Process first 15 frames of test clip
        print("[SMOKE TEST] Running 15 frames through pipeline...")
        coordinator.run(max_frames=15)
        print(f"[SMOKE TEST SUCCESS] Processed {coordinator.frame_count} frames without exceptions.")
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    exit(main())
