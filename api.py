from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import io
from pathlib import Path
from PIL import Image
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

# Render / cloud için CPU daha güvenli
DEVICE = "cpu"

CATARACT_MODEL_PATH = BASE_DIR / "models" / "best_effnetb0.pth"
GATE_MODEL_PATH = BASE_DIR / "models" / "gate_classifier" / "gate_effnetb0_best.pth"

GATE_MIN_CONFIDENCE = 0.90
CATARACT_MIN_CONFIDENCE = 0.55

gate_model = None
cataract_model = None

# -----------------------
# Preprocess
# -----------------------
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
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------
# Load models
# -----------------------
def load_effnet_binary(model_path: Path) -> nn.Module:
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
    try:
        if gate_model is None or cataract_model is None:
            return JSONResponse({
                "ok": False,
                "error": "Models are not loaded yet."
            }, status_code=503)

        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")

        img_np = np.array(img)
        img_np = apply_clahe(img_np)
        img = Image.fromarray(img_np)

        x = tf(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            gate_logits = gate_model(x)
            gate_probs = softmax_probs(gate_logits)

        p_eye = float(gate_probs[0])
        p_not_eye = float(gate_probs[1])
        gate_pred = int(np.argmax(gate_probs))
        gate_label = "eye" if gate_pred == 0 else "not_eye"
        gate_conf = float(np.max(gate_probs))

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

        with torch.no_grad():
            cat_logits = cataract_model(x)
            cat_probs = softmax_probs(cat_logits)

        p_normal = float(cat_probs[0])
        p_cataract = float(cat_probs[1])
        cat_pred = int(np.argmax(cat_probs))
        cat_label = "Cataract" if cat_pred == 1 else "Normal"
        cat_conf = float(np.max(cat_probs))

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
        return JSONResponse({
            "ok": False,
            "error": str(e),
            "type": e.__class__.__name__
        }, status_code=400)
