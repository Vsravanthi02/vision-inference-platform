import json
import platform
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import timm
import mlflow
import mlflow.pytorch
from PIL import Image
from torchvision import transforms
from torch.serialization import add_safe_globals

# ==================================================
# CONFIG (TRUE PATHS)
# ==================================================
MODEL_PATH = Path(r"D:\Vision_mlflow\artifacts\chart_category_vit_model.pt")
CATEGORY_INDEX_PATH = Path(r"D:\Vision_mlflow\artifacts\Vit_Chart_Category_Model\Model\category_to_idx.json")
CHART_TO_CATEGORY_PATH = Path(r"D:\Vision_mlflow\artifacts\Vit_Chart_Category_Model\Model\chart_to_category_used.json")

# sample image used ONLY for demonstration
SAMPLE_IMAGE_PATH = Path(r"D:\Vision_mlflow\Charts\Charts\Pie\pie_chart_3.png")

EXPERIMENT_NAME = "Vision / Chart Category Classification"
REGISTERED_MODEL_NAME = "ChartCategoryClassifier-ViT"

IMG_SIZE = 288
MODEL_NAME = "vit_base_patch16_224"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================================================
# PYTORCH 2.6+ SAFE LOAD (MANDATORY)
# ==================================================
add_safe_globals({
    np.core.multiarray.scalar: np.core.multiarray.scalar
})

# ==================================================
# LOAD CHECKPOINT
# ==================================================
ckpt = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False   # REQUIRED
)

category_to_idx = ckpt["category_to_idx"]
chart_to_category = ckpt["chart_to_category"]
idx_to_category = {v: k for k, v in category_to_idx.items()}
num_classes = len(category_to_idx)

best_val_acc = ckpt.get("metrics", {}).get("best_val_acc", None)
ema_used = ckpt.get("ema", False)

# ==================================================
# REBUILD MODEL (MATCH TRAINING)
# ==================================================
model = timm.create_model(
    MODEL_NAME,
    pretrained=False,
    num_classes=num_classes,
    img_size=IMG_SIZE,
    drop_rate=0.1,
    drop_path_rate=0.1,
)

model.load_state_dict(ckpt["state_dict"], strict=True)
model.eval().to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

# ==================================================
# PREPROCESSING (TRUE)
# ==================================================
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

PREPROCESSING_CONFIG = {
    "resize": f"{IMG_SIZE}x{IMG_SIZE}",
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "tta_used": True,
}

# ==================================================
# SAMPLE PREDICTION (REAL)
# ==================================================
sample_prediction = None
if SAMPLE_IMAGE_PATH.exists():
    img = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top_idx = probs.argmax().item()

    sample_prediction = {
        "image": SAMPLE_IMAGE_PATH.name,
        "predicted_category": idx_to_category[top_idx],
        "confidence_percent": round(float(probs[top_idx]) * 100, 2),
    }

# ==================================================
# ENVIRONMENT METADATA
# ==================================================
ENVIRONMENT = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "timm": timm.__version__,
    "device": str(DEVICE),
    "registered_at": datetime.now().isoformat(),
}

# ==================================================
# MLFLOW LOGGING
# ==================================================
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="chart_category_vit"):

    # ---------------- PARAMETERS ----------------
    mlflow.log_param("architecture", "ViT-B/16")
    mlflow.log_param("input_resolution", f"{IMG_SIZE}x{IMG_SIZE}")
    mlflow.log_param("num_categories", num_classes)
    mlflow.log_param("ema_used", ema_used)

    # ---------------- METRICS ----------------
    if best_val_acc is not None:
        mlflow.log_metric("best_val_accuracy", best_val_acc)

    mlflow.log_metric("model_size_mb", model_size_mb)
    mlflow.log_metric("total_params_millions", round(total_params / 1e6, 2))

    # ---------------- TAGS ----------------
    mlflow.set_tags({
        "task": "chart_category_classification",
        "model_family": "vision_transformer",
        "dataset": "custom_chart_dataset",
        "serving_ready": "yes",
    })

    # ---------------- ARTIFACTS ----------------
    mlflow.log_dict(category_to_idx, "category_to_idx.json")
    mlflow.log_dict(chart_to_category, "chart_to_category.json")
    mlflow.log_dict(PREPROCESSING_CONFIG, "preprocessing.json")
    mlflow.log_dict(ENVIRONMENT, "environment.json")

    if sample_prediction:
        mlflow.log_dict(sample_prediction, "sample_prediction.json")

    # ---------------- MODEL SIGNATURE ----------------
    example_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        example_output = model(example_input)

    signature = mlflow.models.infer_signature(
        example_input.numpy(),
        example_output.numpy()
    )

    # ---------------- LOG MODEL ----------------
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name=REGISTERED_MODEL_NAME,
        signature=signature,
        input_example=example_input.numpy(),
    )

print("✅ Chart Category ViT model successfully registered in MLflow")
