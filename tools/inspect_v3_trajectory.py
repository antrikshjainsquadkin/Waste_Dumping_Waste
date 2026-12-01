import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
json_path = REPO_ROOT / "validation" / "incoming_whatsapp" / "diagnostics" / "stage1_detections_analysis.json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

v3 = data["WhatsApp Video 2026-11-26 at 16.29.38 (3).mp4"]
print("=" * 80)
print("TRAJECTORY ANALYSIS: WhatsApp Video (3)")
print("=" * 80)
for sample in v3["detections_sample"]:
    f = sample["frame"]
    t = sample["timestamp_s"]
    p_boxes = [p["box"] for p in sample["persons"]]
    w_items = [(w["class"], w["conf"], w["box"]) for w in sample["waste"]]
    print(f"Frame {f:03d} (t={t:05.2f}s):")
    for pb in p_boxes:
        print(f"  Person box: {pb}")
    for wcls, wconf, wb in w_items:
        print(f"  Waste ({wcls}, {wconf:.2f}): {wb}")
