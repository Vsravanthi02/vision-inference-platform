#!/usr/bin/env python3
"""
ViT Prototype Builder (Ray + MLflow)

✔ Ray for fast prototype construction
✔ Full prototype metadata logging
✔ Augmentations, thresholds, Ray config logged
✔ MLflow-registered PyFunc model
❌ No serving in this file
"""

# ============================================================
# IMPORTS
# ============================================================
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageFile

import timm
import ray
import mlflow
import mlflow.pyfunc
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = Path(r"D:\Vision_mlflow\artifacts\chart_vit_model_precise.pt")
SUPPORT_DIR = Path(r"D:\Vision_mlflow\charts_selected\charts_selected")
RAY_TMP_DIR = Path(r"D:\Vision_mlflow\ray_tmp")

EXPERIMENT_NAME = "vision/prototypes/vit"
REGISTERED_MODEL_NAME = "ViT-Prototypes"

MODEL_NAME = "vit_base_patch16_224"
IMG_SIZE = 288
TOP_K_IMAGES = 3
NUM_WORKERS = 2

VARIANCE_THRESHOLD = 0.5
SUCCESS_THRESHOLD = 0.9

# ============================================================
# DEVICE
# ============================================================
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"

# ============================================================
# AUGMENTATIONS
# ============================================================
AUGMENTATIONS = [
    "original",
    "horizontal_flip",
    "rotate(+2deg)",
    "rotate(-2deg)",
    "brightness(1.1)",
    "contrast(1.1)",
]

vit_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ============================================================
# RAY INIT
# ============================================================
def init_ray():
    try:
        ray.shutdown()
    except Exception:
        pass

    RAY_TMP_DIR.mkdir(parents=True, exist_ok=True)

    ray.init(
        num_cpus=8,
        num_gpus=1 if HAS_CUDA else 0,
        ignore_reinit_error=True,
        _temp_dir=str(RAY_TMP_DIR),
        logging_level="ERROR",
    )

# ============================================================
# HELPERS
# ============================================================
def load_feature_state(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    if "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    return {k: v for k, v in ckpt.items() if not k.startswith(("head.", "fc."))}


def scan_support_images(root: Path, top_k: int):
    return {
        d.name: sorted(
            [p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )[:top_k]
        for d in root.iterdir() if d.is_dir()
    }


def validate_prototypes(prototypes: Dict[str, torch.Tensor]):
    for cls, proto in prototypes.items():
        if torch.isnan(proto).any() or torch.isinf(proto).any():
            raise ValueError(f"{cls}: NaN/Inf detected")
        if not 0.9 <= proto.norm().item() <= 1.1:
            raise ValueError(f"{cls}: bad norm {proto.norm().item():.3f}")


def save_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def make_json_safe_stats(stats: dict, prototypes: dict) -> dict:
    """Remove tensors; keep only true numeric metadata."""
    out = {}
    for cls, s in stats.items():
        out[cls] = {
            "num_embeddings": s["num_embeddings"],
            "variance": s["variance"],
            "embedding_dim": s["embedding_dim"],
            "prototype_norm": float(prototypes[cls].norm().item()),
            "num_errors": len(s["errors"]),
        }
    return out

# ============================================================
# RAY WORKER
# ============================================================
@ray.remote(num_gpus=0.5 if HAS_CUDA else 0, num_cpus=2)
class ViTPrototypeWorker:
    def __init__(self, feat_state: dict):
        self.device = torch.device(DEVICE)
        self.model = timm.create_model(
            MODEL_NAME, pretrained=False, num_classes=0, img_size=IMG_SIZE
        )
        self.model.load_state_dict(feat_state, strict=False)
        self.model.eval().to(self.device)
        self.embedding_dim = self.model.num_features

    def _augment(self, img: Image.Image):
        white = (255, 255, 255)
        return [
            img,
            img.transpose(Image.FLIP_LEFT_RIGHT),
            img.rotate(2, expand=True, fillcolor=white),
            img.rotate(-2, expand=True, fillcolor=white),
            ImageEnhance.Brightness(img).enhance(1.1),
            ImageEnhance.Contrast(img).enhance(1.1),
        ]

    def build(self, class_name: str, image_paths: List[str]):
        feats, errors = [], []

        for p in image_paths:
            try:
                img = Image.open(p).convert("RGB")
                for aug in self._augment(img):
                    x = vit_transform(aug).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        f = self.model(x)
                    feats.append(f.cpu()[0])
            except Exception as e:
                errors.append(str(e))

        if not feats:
            return None

        stack = torch.stack(feats)
        proto = F.normalize(stack.mean(0), dim=0).cpu().float()

        return {
            "class_name": class_name,
            "prototype": proto,
            "variance": float(stack.var()),
            "num_embeddings": len(feats),
            "embedding_dim": proto.numel(),
            "errors": errors[:5],
        }

# ============================================================
# MLFLOW PYFUNC MODEL
# ============================================================
class ViTPrototypeModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.prototypes = torch.load(context.artifacts["prototypes"], map_location="cpu")

    def predict(self, context, model_input: pd.DataFrame):
        outputs = []
        for emb in model_input.values:
            t = torch.tensor(emb, dtype=torch.float32)
            sims = {cls: float(torch.dot(t, p)) for cls, p in self.prototypes.items()}
            label, score = max(sims.items(), key=lambda x: x[1])
            outputs.append({"label": label, "similarity": score})
        return outputs

# ============================================================
# MAIN
# ============================================================
def main():
    init_ray()
    mlflow.set_experiment(EXPERIMENT_NAME)

    support = scan_support_images(SUPPORT_DIR, TOP_K_IMAGES)
    feat_state = load_feature_state(MODEL_PATH)

    workers = [ViTPrototypeWorker.remote(feat_state) for _ in range(NUM_WORKERS)]
    futures = [
        workers[i % NUM_WORKERS].build.remote(cls, imgs)
        for i, (cls, imgs) in enumerate(support.items())
    ]

    prototypes, stats = {}, {}
    while futures:
        done, futures = ray.wait(futures, num_returns=1)
        r = ray.get(done[0])
        if r:
            prototypes[r["class_name"]] = r["prototype"]
            stats[r["class_name"]] = r

    validate_prototypes(prototypes)

    # -------- JSON-safe version --------
    json_safe_stats = make_json_safe_stats(stats, prototypes)

    with mlflow.start_run(run_name=f"ViT_Prototypes_{DEVICE.upper()}"):
        torch.save(prototypes, "prototypes.pt")

        success_rate = len(prototypes) / len(support)
        avg_variance = float(np.mean([s["variance"] for s in stats.values()]))

        # ---------------- METRICS ----------------
        mlflow.log_metric("success_rate", success_rate)
        mlflow.log_metric("avg_variance", avg_variance)

        # ---------------- ROOT ARTIFACTS ----------------
        mlflow.log_dict(json_safe_stats, "per_class_stats.json")
        mlflow.log_dict({"augmentations": AUGMENTATIONS}, "augmentations.json")

        mlflow.log_dict({
            "backbone": MODEL_NAME,
            "embedding_dim": next(iter(stats.values()))["embedding_dim"],
            "feature_layer": "ViT backbone (no head)",
        }, "feature_extractor.json")

        mlflow.log_dict({
            "num_workers": NUM_WORKERS,
            "cpus_per_worker": 2,
            "gpus_per_worker": 0.5 if HAS_CUDA else 0,
            "device": DEVICE,
        }, "ray_config.json")

        stage = "Production" if (
            success_rate >= SUCCESS_THRESHOLD and avg_variance < VARIANCE_THRESHOLD
        ) else "Staging"

        mlflow.log_dict({
            "success_threshold": SUCCESS_THRESHOLD,
            "variance_threshold": VARIANCE_THRESHOLD,
            "stage_decision": stage,
        }, "prototype_logic.json")

        # ---------------- SAVE + LOG INTO MODEL ----------------
        save_json("per_class_stats.json", json_safe_stats)
        save_json("augmentations.json", {"augmentations": AUGMENTATIONS})
        save_json("feature_extractor.json", {
            "backbone": MODEL_NAME,
            "embedding_dim": next(iter(stats.values()))["embedding_dim"],
            "feature_layer": "ViT backbone (no head)",
        })
        save_json("ray_config.json", {
            "num_workers": NUM_WORKERS,
            "cpus_per_worker": 2,
            "gpus_per_worker": 0.5 if HAS_CUDA else 0,
            "device": DEVICE,
        })
        save_json("prototype_logic.json", {
            "success_threshold": SUCCESS_THRESHOLD,
            "variance_threshold": VARIANCE_THRESHOLD,
            "stage_decision": stage,
        })

        for fname in [
            "per_class_stats.json",
            "augmentations.json",
            "feature_extractor.json",
            "ray_config.json",
            "prototype_logic.json",
        ]:
            mlflow.log_artifact(fname, artifact_path="model")

        signature = infer_signature(
            pd.DataFrame([np.random.randn(next(iter(prototypes.values())).numel())]),
            [{"label": "example", "similarity": 0.9}],
        )

        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=ViTPrototypeModel(),
            artifacts={"prototypes": "prototypes.pt"},
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME,
        )

    client = MlflowClient()
    version = client.get_latest_versions(REGISTERED_MODEL_NAME)[-1].version
    client.transition_model_version_stage(
        REGISTERED_MODEL_NAME,
        version,
        stage,
        archive_existing_versions=True,
    )

    ray.shutdown()
    print(f"✅ ViT Prototypes registered as v{version} → {stage}")


if __name__ == "__main__":
    main()
