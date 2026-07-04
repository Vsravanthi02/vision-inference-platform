import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import json
import platform
import os
from pathlib import Path
from torchvision import models, transforms
from PIL import Image
from datetime import datetime

# ==================================================
# PATHS (CONFIRMED)
# ==================================================
MODEL_PATH = Path(r"D:\Vision_mlflow\artifacts\ResNet_2.pt")
CLASS_INDEX_PATH = Path(r"D:\Vision_mlflow\artifacts\class_to_idx.json")
TEST_IMAGE_PATH = Path(r"D:\Vision_mlflow\charts_selected\charts_selected\area-chart\14_AreaChartJoyPlot__1_AreaJoyPlot.png")

# ==================================================
# LOAD CLASS MAP
# ==================================================
with open(CLASS_INDEX_PATH, "r") as f:
    class_to_idx = json.load(f)

idx_to_class = {v: k for k, v in class_to_idx.items()}
num_classes = len(class_to_idx)

# ==================================================
# MODEL RECONSTRUCTION (MATCHES TRAINING)
# ==================================================
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)

state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# ==================================================
# MODEL STATISTICS (TRUE)
# ==================================================
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)

# ==================================================
# PREPROCESSING (FROM TESTING CODE)
# ==================================================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ==================================================
# RUN SINGLE VERIFIED TEST INFERENCE
# ==================================================
img = Image.open(TEST_IMAGE_PATH).convert("RGB")
x = transform(img).unsqueeze(0)

with torch.no_grad():
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1).item()
    pred_label = idx_to_class[pred_idx]
    confidence = probs[0, pred_idx].item()

# ==================================================
# SAMPLE PREDICTION (NEW — THIS IS THE ONLY ADDITION)
# ==================================================
SAMPLE_PREDICTIONS = [
    {
        "image_name": TEST_IMAGE_PATH.name,
        "predicted_class": pred_label,
        "confidence_percent": round(confidence * 100, 2),
    }
]

# ==================================================
# TRUE TRAINING + TEST METADATA
# ==================================================
TRAINING_PARAMS = {
    "model_name": "ResNet_2",
    "architecture": "ResNet-50",
    "algorithm": "CNN",
    "pretrained": "ImageNet",
    "fine_tuned": True,
    "optimizer": "Adam",
    "learning_rate": 1e-4,
    "loss_function": "CrossEntropyLoss",
    "scheduler": "StepLR",
    "scheduler_step_size": 3,
    "scheduler_gamma": 0.1,
    "batch_size": 32,
    "epochs": 5,
    "validation_split": 0.2,
    "random_seed": 42,
}

DATASET_INFO = {
    "dataset_type": "ImageFolder",
    "image_mode": "RGB",
    "num_classes": num_classes,
    "class_names": list(class_to_idx.keys()),
}

ENVIRONMENT = {
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "os": platform.system(),
    "registration_time": datetime.now().isoformat(),
}

# ==================================================
# MLFLOW REGISTRATION
# ==================================================
mlflow.set_experiment("vision/classification/resnet_models")

with mlflow.start_run(run_name="ResNet_2_with_sample_prediction"):

    # ---------------- PARAMETERS ----------------
    for k, v in TRAINING_PARAMS.items():
        mlflow.log_param(k, v)

    # ---------------- METRICS ----------------
    mlflow.log_metric("best_val_accuracy", 97.33)
    mlflow.log_metric("model_size_mb", model_size_mb)
    mlflow.log_metric("total_params_millions", round(total_params / 1e6, 2))
    mlflow.log_metric("trainable_params_millions", round(trainable_params / 1e6, 2))
    mlflow.log_metric("sample_prediction_confidence", confidence * 100)

    # ---------------- TAGS ----------------
    mlflow.set_tags({
        "task": "chart_image_classification",
        "model_family": "resnet",
        "model_version": "v2",
        "tested": "yes",
        "serving_candidate": "yes",
    })

    # ---------------- ARTIFACTS ----------------
    mlflow.log_dict(DATASET_INFO, "dataset_info.json")
    mlflow.log_dict(class_to_idx, "class_to_idx.json")
    mlflow.log_dict(idx_to_class, "idx_to_class.json")
    mlflow.log_dict(ENVIRONMENT, "environment.json")

    # ✅ SAMPLE PREDICTIONS LOGGED HERE
    mlflow.log_dict(SAMPLE_PREDICTIONS, "sample_predictions.json")

    # ---------------- MODEL SIGNATURE ----------------
    sample_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        sample_output = model(sample_input)

    signature = mlflow.models.infer_signature(
        sample_input.numpy(),
        sample_output.numpy()
    )

    # ---------------- MODEL LOGGING ----------------
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name="ImageClassifier-ResNet2",
        signature=signature,
        input_example=sample_input.numpy(),
    )

print("✅ ResNet_2 registered with sample prediction")
print(f"🧪 Sample prediction → {pred_label} ({confidence*100:.2f}%)")
