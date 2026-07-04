import mlflow
import mlflow.pytorch
import torch
import json
import os
import platform
import timm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==================================================
# PATHS
# ==================================================
MODEL_PATH = Path(r"D:\Vision_mlflow\artifacts\chart_vit_model_precise.pt")
CLASS_INDEX_PATH = Path(r"D:\Vision_mlflow\artifacts\class_to_idx_ViT.json")

# Optional: numpy arrays for confusion matrix
VAL_PRED_PATH = None   # e.g. r"...\val_preds.npy"
VAL_GT_PATH   = None   # e.g. r"...\val_labels.npy"

# ==================================================
# LOAD CLASS MAP
# ==================================================
with open(CLASS_INDEX_PATH, "r", encoding="utf-8") as f:
    class_to_idx = json.load(f)

idx_to_class = {v: k for k, v in class_to_idx.items()}
num_classes = len(class_to_idx)

# ==================================================
# LOAD ViT CHECKPOINT (PyTorch 2.6 SAFE)
# ==================================================
ckpt = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False   # REQUIRED for full checkpoint
)

# Training script saved EMA weights under "state_dict"
state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) else ckpt

model = timm.create_model(
    "vit_base_patch16_224",
    pretrained=False,
    num_classes=num_classes,
    img_size=288,
)
model.load_state_dict(state_dict, strict=True)
model.eval()

# ==================================================
# MODEL STATS (TRUE)
# ==================================================
total_params = sum(p.numel() for p in model.parameters())
model_size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)

# ==================================================
# PREPROCESSING (FROM TRAINING / TESTING)
# ==================================================
PREPROCESSING = {
    "resize": "288x288",
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "tta_enabled": True,
    "tta_ops": ["horizontal_flip", "multi_scale"],
}

# ==================================================
# SAMPLE PREDICTIONS (VERIFIED FROM TEST RUNS)
# ==================================================
SAMPLE_PREDICTIONS = [
    {
        "image": "scatter_color_1.png",
        "top_1": "jitter-chart",
        "confidence": 0.1554,
        "top_5": [
            ["jitter-chart", 0.1554],
            ["timeline", 0.1083],
            ["line-line-chart", 0.0705],
            ["line-area-chart", 0.0550],
            ["dot-strip-plot", 0.0379],
        ],
    },
    {
        "image": "line_clustered_chart11.png",
        "top_1": "dual-axis-bar-line",
        "confidence": 0.2324,
        "top_5": [
            ["dual-axis-bar-line", 0.2324],
            ["dual-axis-stacked-bar-line", 0.2263],
            ["grouped-bar-chart", 0.0985],
            ["waterfall-chart-connected", 0.0895],
            ["bar-in-bar-chart", 0.0332],
        ],
    },
]

# ==================================================
# ENVIRONMENT (FACTUAL)
# ==================================================
ENVIRONMENT = {
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "timm_version": timm.__version__,
    "os": platform.system(),
    "registered_at": datetime.now().isoformat(),
}

# ==================================================
# MLFLOW REGISTRATION
# ==================================================
mlflow.set_experiment("vision/classification/vit")

with mlflow.start_run(run_name="ViT_precise_EMA"):

    # ---------------- PARAMETERS ----------------
    mlflow.log_param("architecture", "ViT-B/16")
    mlflow.log_param("input_resolution", "288x288")
    mlflow.log_param("pretrained_on", "ImageNet")
    mlflow.log_param("ema_used", True)
    mlflow.log_param("tta_used", True)

    # ---------------- METRICS ----------------
    mlflow.log_metric("best_val_accuracy", 90.18)
    mlflow.log_metric("model_size_mb", model_size_mb)
    mlflow.log_metric("total_params_millions", round(total_params / 1e6, 2))

    # ---------------- ARTIFACTS ----------------
    mlflow.log_dict(PREPROCESSING, "preprocessing.json")
    mlflow.log_dict(class_to_idx, "class_to_idx.json")
    mlflow.log_dict(idx_to_class, "idx_to_class.json")
    mlflow.log_dict(SAMPLE_PREDICTIONS, "sample_predictions.json")
    mlflow.log_dict(ENVIRONMENT, "environment.json")

    # ---------------- CONFUSION MATRIX ----------------
    if VAL_PRED_PATH and VAL_GT_PATH:
        y_pred = np.load(VAL_PRED_PATH)
        y_true = np.load(VAL_GT_PATH)

        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(10, 10))
        ConfusionMatrixDisplay(cm).plot(ax=ax, xticks_rotation=90)
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        mlflow.log_artifact("confusion_matrix.png")

    # ---------------- MODEL LOGGING ----------------
    sample_input = torch.randn(1, 3, 288, 288)
    sample_output = model(sample_input)

    signature = mlflow.models.infer_signature(
        sample_input.numpy(),
        sample_output.detach().numpy(),
    )

    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name="ImageClassifier-ViT",
        signature=signature,
        input_example=sample_input.numpy(),
    )

print("✅ ViT (EMA) model cleanly registered in MLflow")
