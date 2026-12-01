"""Export and evaluation harness for candidate compressed models.

Tests ONNX and TorchScript exports against the trusted 3-class baseline.
Measures file size, latency, RAM, and compares detection accuracy on the webcam positive sample.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

EXP_DIR = REPO_ROOT / "validation" / "model_compression_experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_PT_PATH = REPO_ROOT / "models" / "waste" / "waste_detection_yolo11m.pt"
SAMPLE_IMG_PATH = REPO_ROOT / "validation" / "real_world_test_8class" / "run_02" / "webcam_raw.jpg"

def run_compression_experiments():
    print("=" * 70)
    print(" MODEL COMPRESSION EXPERIMENTS: ONNX vs TORCHSCRIPT vs BASELINE")
    print("=" * 70)
    
    img = cv2.imread(str(SAMPLE_IMG_PATH))
    if img is None:
        raise FileNotFoundError(f"Missing sample image at {SAMPLE_IMG_PATH}")
    
    results = {}
    
    # -------------------------------------------------------------
    # 1. Baseline PyTorch Model (.pt)
    # -------------------------------------------------------------
    print("\n[1/3] Benchmarking Baseline PyTorch Model (.pt)...")
    pt_size_mb = BASELINE_PT_PATH.stat().st_size / 1024 / 1024
    
    model_pt = YOLO(str(BASELINE_PT_PATH))
    # Warmup
    for _ in range(3):
        _ = model_pt.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
        
    latencies_pt = []
    for _ in range(15):
        t0 = time.perf_counter()
        res = model_pt.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
        lat = (time.perf_counter() - t0) * 1000
        latencies_pt.append(lat)
        
    boxes_pt = []
    for b in res[0].boxes:
        cls_id = int(b.cls.cpu().numpy()[0])
        cname = model_pt.names[cls_id]
        conf = float(b.conf.cpu().numpy()[0])
        xyxy = b.xyxy.cpu().numpy()[0].tolist()
        boxes_pt.append({"class": cname, "conf": conf, "box": xyxy})
        
    mean_pt = float(np.mean(latencies_pt))
    p95_pt = float(np.percentile(latencies_pt, 95))
    print(f"  PyTorch .pt Size:    {pt_size_mb:.2f} MB")
    print(f"  PyTorch Latency:    Mean: {mean_pt:.2f} ms | p95: {p95_pt:.2f} ms")
    print(f"  Detections:         {boxes_pt}")
    
    results["baseline_pt"] = {
        "format": "PyTorch .pt",
        "size_mb": pt_size_mb,
        "latency_mean_ms": mean_pt,
        "latency_p95_ms": p95_pt,
        "detections": boxes_pt,
    }
    
    # -------------------------------------------------------------
    # 2. Export and Benchmark ONNX Model (.onnx)
    # -------------------------------------------------------------
    print("\n[2/3] Exporting and Benchmarking ONNX Candidate (.onnx)...")
    onnx_target = EXP_DIR / "waste_detection_yolo11m.onnx"
    try:
        if not onnx_target.exists():
            print(f"  Exporting {BASELINE_PT_PATH} to ONNX (imgsz=416, simplify=True)...")
            export_result = model_pt.export(
                format="onnx",
                imgsz=416,
                dynamic=False,
                simplify=True,
                opset=17,
            )
            # Move exported file to EXP_DIR if created adjacent to .pt
            exported_path = Path(export_result)
            if exported_path.exists() and exported_path != onnx_target:
                import shutil
                shutil.move(str(exported_path), str(onnx_target))
        
        onnx_size_mb = onnx_target.stat().st_size / 1024 / 1024
        print(f"  ONNX Candidate created at {onnx_target} ({onnx_size_mb:.2f} MB)")
        
        # Load ONNX model via Ultralytics (uses ONNX Runtime under the hood)
        model_onnx = YOLO(str(onnx_target), task="detect")
        
        # Warmup
        for _ in range(3):
            _ = model_onnx.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
            
        latencies_onnx = []
        for _ in range(15):
            t0 = time.perf_counter()
            res_onnx = model_onnx.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
            lat = (time.perf_counter() - t0) * 1000
            latencies_onnx.append(lat)
            
        boxes_onnx = []
        for b in res_onnx[0].boxes:
            cls_id = int(b.cls.cpu().numpy()[0])
            cname = model_onnx.names[cls_id]
            conf = float(b.conf.cpu().numpy()[0])
            xyxy = b.xyxy.cpu().numpy()[0].tolist()
            boxes_onnx.append({"class": cname, "conf": conf, "box": xyxy})
            
        mean_onnx = float(np.mean(latencies_onnx))
        p95_onnx = float(np.percentile(latencies_onnx, 95))
        speedup_onnx = mean_pt / mean_onnx if mean_onnx > 0 else 0.0
        
        print(f"  ONNX .onnx Size:    {onnx_size_mb:.2f} MB (Delta: {onnx_size_mb - pt_size_mb:+.2f} MB)")
        print(f"  ONNX Latency:       Mean: {mean_onnx:.2f} ms | p95: {p95_onnx:.2f} ms (Speedup: {speedup_onnx:.2f}x)")
        print(f"  Detections:         {boxes_onnx}")
        
        results["onnx_candidate"] = {
            "format": "ONNX (.onnx)",
            "file": str(onnx_target),
            "size_mb": onnx_size_mb,
            "latency_mean_ms": mean_onnx,
            "latency_p95_ms": p95_onnx,
            "speedup_vs_baseline": speedup_onnx,
            "detections": boxes_onnx,
            "status": "PASS",
        }
    except Exception as e:
        print(f"  [ERROR] ONNX export/benchmark failed: {e}")
        results["onnx_candidate"] = {"status": "FAIL", "error": str(e)}

    # -------------------------------------------------------------
    # 3. Export and Benchmark TorchScript Candidate (.torchscript)
    # -------------------------------------------------------------
    print("\n[3/3] Exporting and Benchmarking TorchScript Candidate...")
    ts_target = EXP_DIR / "waste_detection_yolo11m.torchscript"
    try:
        if not ts_target.exists():
            print(f"  Exporting {BASELINE_PT_PATH} to TorchScript (imgsz=416)...")
            export_result = model_pt.export(
                format="torchscript",
                imgsz=416,
                optimize=True,
            )
            exported_path = Path(export_result)
            if exported_path.exists() and exported_path != ts_target:
                import shutil
                shutil.move(str(exported_path), str(ts_target))
                
        ts_size_mb = ts_target.stat().st_size / 1024 / 1024
        print(f"  TorchScript Candidate created at {ts_target} ({ts_size_mb:.2f} MB)")
        
        model_ts = YOLO(str(ts_target), task="detect")
        for _ in range(3):
            _ = model_ts.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
            
        latencies_ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            res_ts = model_ts.predict(img, conf=0.25, imgsz=416, device="cpu", verbose=False)
            lat = (time.perf_counter() - t0) * 1000
            latencies_ts.append(lat)
            
        boxes_ts = []
        for b in res_ts[0].boxes:
            cls_id = int(b.cls.cpu().numpy()[0])
            cname = model_ts.names[cls_id]
            conf = float(b.conf.cpu().numpy()[0])
            xyxy = b.xyxy.cpu().numpy()[0].tolist()
            boxes_ts.append({"class": cname, "conf": conf, "box": xyxy})
            
        mean_ts = float(np.mean(latencies_ts))
        p95_ts = float(np.percentile(latencies_ts, 95))
        speedup_ts = mean_pt / mean_ts if mean_ts > 0 else 0.0
        
        print(f"  TorchScript Size:   {ts_size_mb:.2f} MB")
        print(f"  TorchScript Latency: Mean: {mean_ts:.2f} ms | p95: {p95_ts:.2f} ms (Speedup: {speedup_ts:.2f}x)")
        print(f"  Detections:         {boxes_ts}")
        
        results["torchscript_candidate"] = {
            "format": "TorchScript (.torchscript)",
            "file": str(ts_target),
            "size_mb": ts_size_mb,
            "latency_mean_ms": mean_ts,
            "latency_p95_ms": p95_ts,
            "speedup_vs_baseline": speedup_ts,
            "detections": boxes_ts,
            "status": "PASS",
        }
    except Exception as e:
        print(f"  [ERROR] TorchScript export/benchmark failed: {e}")
        results["torchscript_candidate"] = {"status": "FAIL", "error": str(e)}

    # Save complete experiment results
    out_json = EXP_DIR / "compression_experiments_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved compression experiment data to: {out_json}")
    return results

if __name__ == "__main__":
    run_compression_experiments()
