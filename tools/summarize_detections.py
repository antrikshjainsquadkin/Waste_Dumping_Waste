import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
json_path = REPO_ROOT / "validation" / "incoming_whatsapp" / "diagnostics" / "stage1_detections_analysis.json"

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

for vf, info in data.items():
    print("=" * 80)
    print(vf)
    print(f"Total Frames: {info['total_frames']} | Sampled: {info['sampled_frames']}")
    # Print first few samples
    for sample in info['detections_sample'][:5]:
        p_str = f"Persons={len(sample['persons'])}"
        w_str = ", ".join([f"{w['class']}({w['conf']:.2f})" for w in sample['waste']]) or "None"
        print(f"  Frame {sample['frame']:03d} (t={sample['timestamp_s']:05.2f}s): {p_str} | Waste: {w_str}")
    print("  ...")
    # Print middle samples around t=3s to 6s
    mid_samples = [s for s in info['detections_sample'] if 2.5 <= s['timestamp_s'] <= 6.5]
    for sample in mid_samples[:5]:
        p_str = f"Persons={len(sample['persons'])}"
        w_str = ", ".join([f"{w['class']}({w['conf']:.2f})" for w in sample['waste']]) or "None"
        print(f"  Frame {sample['frame']:03d} (t={sample['timestamp_s']:05.2f}s): {p_str} | Waste: {w_str}")
    print("  ...")
    # Print last samples
    for sample in info['detections_sample'][-4:]:
        p_str = f"Persons={len(sample['persons'])}"
        w_str = ", ".join([f"{w['class']}({w['conf']:.2f})" for w in sample['waste']]) or "None"
        print(f"  Frame {sample['frame']:03d} (t={sample['timestamp_s']:05.2f}s): {p_str} | Waste: {w_str}")
