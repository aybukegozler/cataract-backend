from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import io
import time
import traceback
from pathlib import Path

from PIL import Image, ImageFile
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2

app = FastAPI()

# -----------------------
# CONFIG
# -----------------------
BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cpu"

CATARACT_MODEL_PATH = BASE_DIR / "models" / "best_effnetb0.pth"
GATE_MODEL_PATH = BASE_DIR / "models" / "gate_classifier" / "gate_effnetb0_best.pth"

GATE_MIN_CONFIDENCE = 0.90
CATARACT_MIN_CONFIDENCE = 0.55

# Görselin işlenmeden önce indirileceği en uzun kenar (px).
# Model girişi zaten 224x224; bundan büyüğü gereksiz RAM/CPU harcar.
MAX_PROCESS_SIDE = 512

gate_model = None
cataract_model = None

# Bozuk/truncated görsellerde daha toleranslı ol
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------
# Preprocess
# -----------------------
def safe_resize_for_processing(img: Image.Image, max_side: int = 512) -> Image.Image:
    w, h = img.size
    longest = max(w, h)

    if longest <= max_side:
        return img

    scale = max_side / float(longest)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return img.resize((new_w, new_h), Image.LANCZOS)

def apply_clahe(img_rgb_np: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------
# Load models
# -----------------------
def load_effnet_binary(model_path: Path) -> nn.Module:
    print(f"Loading model from: {model_path}")
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)

    state = torch.load(str(model_path), map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model

@app.on_event("startup")
def startup_load_models():
    global gate_model, cataract_model
    print("Loading models...")
    gate_model = load_effnet_binary(GATE_MODEL_PATH)
    cataract_model = load_effnet_binary(CATARACT_MODEL_PATH)
    print("Models loaded successfully.")

# -----------------------
# Helpers
# -----------------------
def softmax_probs(logits: torch.Tensor) -> np.ndarray:
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    return probs

def format_pct(x: float) -> float:
    return float(np.round(x * 100.0, 1))

@app.get("/")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "gate_loaded": gate_model is not None,
        "cataract_loaded": cataract_model is not None
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    t0 = time.time()
    stage = "start"

    try:
        if gate_model is None or cataract_model is None:
            return JSONResponse({
                "ok": False,
                "error": "Models are not loaded yet."
            }, status_code=503)

        # 1) Dosyayı oku
        stage = "read_upload"
        contents = await file.read()
        print(f"[predict] filename={file.filename}, bytes={len(contents)}")

        # 2) PIL ile aç
        stage = "open_image"
        img = Image.open(io.BytesIO(contents))
        print(f"[predict] opened image mode={img.mode}, size={img.size}, format={img.format}")

        # 2.5) Galeri fotoğrafları çok büyük olabilir (ör. 12MP).
        # draft(), JPEG'i tam çözünürlükte belleğe açmadan DCT ölçekleyerek
        # çözer; böylece RAM kullanımı ciddi şekilde düşer ve OOM (502) önlenir.
        stage = "draft_downscale"
        try:
            img.draft("RGB", (MAX_PROCESS_SIDE, MAX_PROCESS_SIDE))
        except Exception:
            pass

        # 3) RGB'ye çevir
        stage = "convert_rgb"
        img = img.convert("RGB")

        # 4) Büyük görselleri küçült
        stage = "safe_resize"
        img = safe_resize_for_processing(img, max_side=MAX_PROCESS_SIDE)
        print(f"[predict] resized image size={img.size}")

        # 5) NumPy'ye çevir
        stage = "to_numpy"
        img_np = np.array(img)
        print(f"[predict] numpy shape={img_np.shape}, dtype={img_np.dtype}")

        # 6) CLAHE
        stage = "apply_clahe"
        img_np = apply_clahe(img_np)

        # 7) PIL'e geri çevir
        stage = "from_numpy"
        img = Image.fromarray(img_np)

        # 8) Transform
        stage = "transform_tensor"
        x = tf(img).unsqueeze(0).to(DEVICE)

        # 9) Gate inference
        stage = "gate_inference"
        with torch.no_grad():
            gate_logits = gate_model(x)
            gate_probs = softmax_probs(gate_logits)

        p_eye = float(gate_probs[0])
        p_not_eye = float(gate_probs[1])
        gate_pred = int(np.argmax(gate_probs))
        gate_label = "eye" if gate_pred == 0 else "not_eye"
        gate_conf = float(np.max(gate_probs))

        print(
            f"[predict] gate_label={gate_label}, gate_conf={gate_conf:.4f}, "
            f"p_eye={p_eye:.4f}, p_not_eye={p_not_eye:.4f}"
        )

        if gate_conf < GATE_MIN_CONFIDENCE:
            return JSONResponse({
                "ok": False,
                "stage": "gate",
                "uncertain": True,
                "message": f"Gate confidence too low (<{GATE_MIN_CONFIDENCE}).",
                "gate": {
                    "predicted_label": gate_label,
                    "confidence": format_pct(gate_conf),
                    "eye_probability": format_pct(p_eye),
                    "not_eye_probability": format_pct(p_not_eye),
                }
            }, status_code=200)

        if gate_label == "not_eye":
            return JSONResponse({
                "ok": False,
                "stage": "gate",
                "uncertain": True,
                "message": "Image is not a retina/eye image. Cataract model not applied.",
                "gate": {
                    "predicted_label": gate_label,
                    "confidence": format_pct(gate_conf),
                    "eye_probability": format_pct(p_eye),
                    "not_eye_probability": format_pct(p_not_eye),
                }
            }, status_code=200)

        # 10) Cataract inference
        stage = "cataract_inference"
        with torch.no_grad():
            cat_logits = cataract_model(x)
            cat_probs = softmax_probs(cat_logits)

        p_normal = float(cat_probs[0])
        p_cataract = float(cat_probs[1])
        cat_pred = int(np.argmax(cat_probs))
        cat_label = "Cataract" if cat_pred == 1 else "Normal"
        cat_conf = float(np.max(cat_probs))

        print(
            f"[predict] cat_label={cat_label}, cat_conf={cat_conf:.4f}, "
            f"p_cataract={p_cataract:.4f}, p_normal={p_normal:.4f}"
        )

        if cat_conf < CATARACT_MIN_CONFIDENCE:
            return JSONResponse({
                "ok": True,
                "stage": "cataract",
                "uncertain": True,
                "message": f"Cataract confidence too low (<{CATARACT_MIN_CONFIDENCE}).",
                "gate": {
                    "predicted_label": gate_label,
                    "confidence": format_pct(gate_conf),
                    "eye_probability": format_pct(p_eye),
                    "not_eye_probability": format_pct(p_not_eye),
                },
                "cataract": {
                    "predicted_label": cat_label,
                    "confidence": format_pct(cat_conf),
                    "cataract_probability": format_pct(p_cataract),
                    "normal_probability": format_pct(p_normal),
                }
            }, status_code=200)

        print(f"[predict] finished successfully in {time.time() - t0:.2f}s")

        return JSONResponse({
            "ok": True,
            "stage": "cataract",
            "uncertain": False,
            "gate": {
                "predicted_label": gate_label,
                "confidence": format_pct(gate_conf),
                "eye_probability": format_pct(p_eye),
                "not_eye_probability": format_pct(p_not_eye),
            },
            "cataract": {
                "predicted_label": cat_label,
                "confidence": format_pct(cat_conf),
                "cataract_probability": format_pct(p_cataract),
                "normal_probability": format_pct(p_normal),
            }
        }, status_code=200)

    except Exception as e:
        print(f"[predict][ERROR] stage={stage} error={repr(e)}")
        traceback.print_exc()

        return JSONResponse({
            "ok": False,
            "error": str(e),
            "type": e.__class__.__name__,
            "stage": stage
        }, status_code=400)