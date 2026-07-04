import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import json
import platform
import os
from pathlib import Path
from torchvision import models
import numpy as np
from datetime import datetime

# ==================================================
# PATHS
# ==================================================
MODEL_PATH = Path(r"D:\Vision_mlflow\artifacts\ResNet_1.pt")
CLASS_INDEX_PATH = Path(r"D:\Vision_mlflow\artifacts\class_to_idx.json")

# ==================================================
# LOAD LABEL MAP (TRUE)
# ==================================================
with open(CLASS_INDEX_PATH, "r") as f:
    class_to_idx = json.load(f)

num_classes = len(class_to_idx)
idx_to_class = {v: k for k, v in class_to_idx.items()}

# ==================================================
# MODEL RECONSTRUCTION (EXACT)
# ==================================================
try:
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    pretrained_source = "ImageNet (ResNet50_Weights.DEFAULT)"
except Exception:
    model = models.resnet50(pretrained=True)
    pretrained_source = "ImageNet (legacy pretrained=True)"

model.fc = nn.Linear(model.fc.in_features, num_classes)

state_dict = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)
model.load_state_dict(state_dict)
model.eval()

# ==================================================
# MODEL STATISTICS (TRUE)
# ==================================================
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
model_size_mb = os.path.getsize(MODEL_PATH) / (1024 * 1024)

# ==================================================
# TRAINING CONFIG — FROM CODE (TRUE)
# ==================================================
TRAINING_PARAMS = {
    "model_name": "ResNet_1",
    "architecture": "ResNet-50",
    "algorithm": "CNN",
    "pretrained": pretrained_source,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "loss_function": "CrossEntropyLoss",
    "scheduler": "StepLR",
    "scheduler_step_size": 5,
    "scheduler_gamma": 0.1,
    "batch_size": 32,
    "epochs": 10,
    "validation_split": 0.2,
    "random_seed": 42,
}

# ==================================================
# ARCHITECTURE DETAILS (DERIVED)
# ==================================================
ARCHITECTURE_DETAILS = {
    "base_model": "ResNet-50",
    "input_channels": 3,
    "input_size": "224x224",
    "output_classes": num_classes,
    "total_parameters": total_params,
    "trainable_parameters": trainable_params,
    "parameter_count_millions": round(total_params / 1e6, 2),
    "modified_layers": ["fc"],
}

# ==================================================
# PREPROCESSING (FROM TRAINING CODE)
# ==================================================
PREPROCESSING = {
    "train": [
        "RandomResizedCrop(224)",
        "RandomHorizontalFlip",
        "ToTensor",
        "Normalize(ImageNet mean/std)",
    ],
    "validation": [
        "Resize(256)",
        "CenterCrop(224)",
        "ToTensor",
        "Normalize(ImageNet mean/std)",
    ],
}

NORMALIZATION = {
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "source": "ImageNet",
}

# ==================================================
# DATASET FACTS (TRUE)
# ==================================================
DATASET_INFO = {
    "dataset_type": "ImageFolder",
    "label_source": "directory_names",
    "image_mode": "RGB",
    "num_classes": num_classes,
    "class_names": list(class_to_idx.keys()),
}

# ==================================================
# ENVIRONMENT (TRUE)
# ==================================================
ENVIRONMENT = {
    "python_version": platform.python_version(),
    "torch_version": torch.__version__,
    "os": platform.system(),
    "registration_time": datetime.utcnow().isoformat(),
}

# ==================================================
# MODEL CARD (FACTUAL)
# ==================================================
MODEL_CARD = f"""
# ResNet_1 — Chart Image Classifier

## Architecture
- ResNet-50 CNN
- Pretrained on ImageNet
- Final FC layer replaced

## Task
- Multi-class chart image classification
- Output: logits for {num_classes} classes

## Training
- Optimizer: Adam
- Loss: CrossEntropyLoss
- LR: 0.001
- Epochs: 10
- Batch size: 32
- Validation split: 20%

## Input
- RGB images
- Size: 224x224
- Normalization: ImageNet mean/std

## Artifacts
- Model weights (.pt)
- Label mapping
- Preprocessing config

## Limitations
- Designed only for chart images
- Requires fixed preprocessing
"""

# ==================================================
# MLFLOW REGISTRATION
# ==================================================
mlflow.set_experiment("vision/classification/resnet_models")

with mlflow.start_run(run_name="ResNet_1_clean"):

    # ---------------- PARAMETERS ----------------
    for k, v in TRAINING_PARAMS.items():
        mlflow.log_param(k, v)

    # ---------------- METRICS ----------------
    mlflow.log_metric("model_size_mb", model_size_mb)
    mlflow.log_metric("total_params_millions", round(total_params / 1e6, 2))
    mlflow.log_metric("trainable_params_millions", round(trainable_params / 1e6, 2))

    # ---------------- TAGS ----------------
    mlflow.set_tags({
        "task": "chart_image_classification",
        "framework": "pytorch",
        "model_family": "resnet",
        "input_type": "image",
        "output_type": "logits",
    })

    # ---------------- ARTIFACTS ----------------
    mlflow.log_dict(ARCHITECTURE_DETAILS, "architecture_details.json")
    mlflow.log_dict(PREPROCESSING, "preprocessing.json")
    mlflow.log_dict(NORMALIZATION, "normalization.json")
    mlflow.log_dict(DATASET_INFO, "dataset_info.json")
    mlflow.log_dict(class_to_idx, "class_to_idx.json")
    mlflow.log_dict(idx_to_class, "idx_to_class.json")
    mlflow.log_dict(ENVIRONMENT, "environment.json")
    mlflow.log_text(MODEL_CARD, "MODEL_CARD.md")

    # ---------------- SIGNATURE ----------------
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
        registered_model_name="ImageClassifier-ResNet1",
        signature=signature,
        input_example=sample_input.numpy(),
    )

print("✅ ResNet_1 registered with ONLY verified facts")
print(f"📦 Model size: {model_size_mb:.2f} MB")
print(f"🔢 Parameters: {round(total_params / 1e6, 2)}M")
print(f"🎯 Classes: {num_classes}")
