#!/usr/bin/env python3
"""
Unified Vision Model Serving (Ray Serve + MLflow)

✔ ResNet1 (chart type)
✔ ResNet2 (chart type)
✔ ViT (chart type)
✔ ChartCategory ViT (category)
✔ ViT Prototypes (similarity-based)
✔ Swagger UI
✔ SAFE MLflow artifact loading
"""

# ============================================================
# IMPORTS
# ============================================================

import json
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image

from fastapi import FastAPI, UploadFile, File
from torchvision import transforms

import ray
from ray import serve
import mlflow
from mlflow.tracking import MlflowClient

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# ============================================================
# MODEL URIs (MLflow Registry)
# ============================================================

RESNET1_URI  = "models:/ImageClassifier-ResNet1@production"
RESNET2_URI  = "models:/ImageClassifier-ResNet2@production"
VIT_URI      = "models:/ImageClassifier-ViT@production"
CATEGORY_URI = "models:/ChartCategoryClassifier-ViT@production"
PROTO_URI    = "models:/ViT-Prototypes@production"

# ============================================================
# IMAGE TRANSFORMS (AUTHORITATIVE)
# ============================================================

IMG_224 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

IMG_288 = transforms.Compose([
    transforms.Resize((288, 288)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI(title="Vision Model Zoo", version="0.1.0")

# ============================================================
# SAFE MLflow ARTIFACT LOADER
# ============================================================

def load_json_from_model(model_uri: str, filename: Optional[str]):
    """
    Loads JSON artifact from the RUN backing a registered model.
    Returns None if artifact is missing.
    """
    if filename is None:
        return None

    try:
        client = MlflowClient()
        model_name, alias = model_uri.replace("models:/", "").split("@")

        mv = client.get_model_version_by_alias(model_name, alias)
        run_id = mv.run_id

        with tempfile.TemporaryDirectory() as tmp:
            local_path = client.download_artifacts(run_id, filename, tmp)
            with open(local_path, "r") as f:
                return json.load(f)

    except Exception as e:
        print(f"⚠️ Artifact not found: {filename} ({e})")
        return None

# ============================================================
# IMAGE READER
# ============================================================

def read_image(file: UploadFile) -> Image.Image:
    return Image.open(file.file).convert("RGB")

# ============================================================
# RAY SERVE DEPLOYMENT
# ============================================================

@serve.deployment(num_replicas=1)
@serve.ingress(app)
class VisionService:

    def __init__(self):
        print("📦 Loading models from MLflow Registry...")

        # -------------------------
        # LOAD TORCH MODELS
        # -------------------------

        self.resnet1  = mlflow.pytorch.load_model(RESNET1_URI).to(DEVICE).eval()
        self.resnet2  = mlflow.pytorch.load_model(RESNET2_URI).to(DEVICE).eval()
        self.vit      = mlflow.pytorch.load_model(VIT_URI).to(DEVICE).eval()
        self.category = mlflow.pytorch.load_model(CATEGORY_URI).to(DEVICE).eval()

        # -------------------------
        # LOAD PROTOTYPE PYFUNC MODEL
        # -------------------------

        self.proto_model = mlflow.pyfunc.load_model(PROTO_URI)

        # -------------------------
        # LOAD LABEL MAPPINGS
        # -------------------------

        self.idx_to_class = {
            "resnet1": load_json_from_model(RESNET1_URI, "idx_to_class.json"),
            "resnet2": load_json_from_model(RESNET2_URI, "idx_to_class.json"),
            "vit":     load_json_from_model(VIT_URI, "idx_to_class.json"),
        }

        self.category_to_idx = load_json_from_model(
            CATEGORY_URI, "category_to_idx.json"
        )

        # Invert category mapping
        self.idx_to_category = {
            int(v): k for k, v in self.category_to_idx.items()
        }

        print("✅ All models & artifacts loaded successfully")

    # ========================================================
    # ENDPOINTS
    # ========================================================

    @app.post("/resnet1/predict")
    async def resnet1_predict(self, file: UploadFile = File(...)):
        img = IMG_224(read_image(file)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(self.resnet1(img), dim=1)
        idx = probs.argmax().item()
        return {
            "model": "ResNet1",
            "label": self.idx_to_class["resnet1"][str(idx)],
            "confidence": float(probs.max()),
        }

    @app.post("/resnet2/predict")
    async def resnet2_predict(self, file: UploadFile = File(...)):
        img = IMG_224(read_image(file)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(self.resnet2(img), dim=1)
        idx = probs.argmax().item()
        return {
            "model": "ResNet2",
            "label": self.idx_to_class["resnet2"][str(idx)],
            "confidence": float(probs.max()),
        }

    @app.post("/vit/predict")
    async def vit_predict(self, file: UploadFile = File(...)):
        img = IMG_288(read_image(file)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(self.vit(img), dim=1)
        idx = probs.argmax().item()
        return {
            "model": "ViT",
            "label": self.idx_to_class["vit"][str(idx)],
            "confidence": float(probs.max()),
        }

    @app.post("/category/predict")
    async def category_predict(self, file: UploadFile = File(...)):
        img = IMG_288(read_image(file)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = self.category(img)
        idx = logits.argmax(dim=1).item()
        return {
            "model": "ChartCategory-ViT",
            "category": self.idx_to_category[idx],
        }

    # ========================================================
    # ✅ FIXED PROTOTYPE ENDPOINT
    # ========================================================

    @app.post("/vit-prototypes/predict")
    async def prototype_predict(self, file: UploadFile = File(...)):
        try:
            img = IMG_288(read_image(file)).unsqueeze(0)
            embedding = img.numpy().reshape(1, -1)

            # PyFunc REQUIRES DataFrame
            df = pd.DataFrame(embedding)

            result = self.proto_model.predict(df)

            if isinstance(result, np.ndarray):
                result = result.tolist()
            elif hasattr(result, "to_dict"):
                result = result.to_dict()

            return {
                "model": "ViT-Prototypes",
                "result": result,
            }

        except Exception as e:
            return {
                "error": str(e),
                "error_type": type(e).__name__,
            }

# ============================================================
# MAIN
# ============================================================

def main():
    ray.shutdown()
    ray.init(ignore_reinit_error=True)

    serve.start(http_options={"host": "0.0.0.0", "port": 8050})
    serve.run(VisionService.bind())

    print("🚀 Vision Model Zoo LIVE")
    print("📘 Swagger UI → http://127.0.0.1:8050/docs")

    import time
    while True:
        time.sleep(3600)

if __name__ == "__main__":
    main()
