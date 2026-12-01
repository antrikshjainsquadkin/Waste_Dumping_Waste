"""Read-only probe for face recognition behavior on saved crops and 16.29.37.mp4 timeline."""

from pathlib import Path
import sys
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.recognition.face_adapter import FaceRecognitionAdapter

def main():
    adapter = FaceRecognitionAdapter(
        faces_json_path=REPO_ROOT / "data" / "faces.json",
        model_name="buffalo_s",
        similarity_threshold=0.50,
        ambiguity_margin=0.03,
        min_det_score=0.35,
        min_face_size_px=30,
        min_sharpness=12.0,
    )
    ok = adapter.initialize()
    print(f"Adapter initialized: {ok}, enrolled count: {len(adapter._registry)}")

    evi_dir = REPO_ROOT / "validation" / "incoming_whatsapp" / "isolated_run" / "evidence"
    for jpg in sorted(evi_dir.glob("*_face.jpg")):
        img = cv2.imread(str(jpg))
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        faces = adapter._app.get(img)
        if not faces:
            # Try padded border for tight crops
            padded = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            faces = adapter._app.get(padded)
            src = "padded"
        else:
            src = "direct"
        if not faces:
            print(f"{jpg.name}: shape={w}x{h}, sharp={sharp:.1f} -> no face re-detected on crop")
            continue
        f = faces[0]
        emb = f.embedding / np.linalg.norm(f.embedding)
        sims = sorted([(k, float(np.dot(emb, v))) for k, v in adapter._registry.items()], key=lambda x: x[1], reverse=True)
        top_s = sims[0][1]
        sec_s = sims[1][1] if len(sims) > 1 else 0.0
        delta = top_s - sec_s
        print(f"{jpg.name}: shape={w}x{h}, sharp={sharp:.1f}, det={f.det_score:.3f} ({src}) -> top_sim={top_s:.3f}, second_sim={sec_s:.3f}, delta={delta:.3f}")

if __name__ == "__main__":
    main()
