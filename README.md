🧠 Vision Model

🎯 Moto

“Train once, register properly, serve many models together, and test them easily.”

This project shows how to:
- Register multiple vision models in MLflow
- Store all required metadata and artifacts safely
- Host all models together using Ray Serve
- Test predictions using a simple web UI (Swagger)

📦 Requirements
1️⃣ Python Version
    Python 3.10 or 3.11

2️⃣ Install Dependencies
Create a virtual environment (recommended):
    python -m venv venv
    venv\Scripts\activate   # Windows

Install requirements:
    pip install -r requirements.txt

📁 File Description (Simple Terms)
🔹 Model Registration Files (models/)
File	What it does
ResNet1_mlflow.py	Registers ResNet-1 chart classifier
ResNet2_mlflow.py	Registers ResNet-2 chart classifier
vit_mlflow.py	Registers ViT chart classifier
category_vit_mlflow.py	Registers Chart Category ViT
vit_prototype_builder.py	Builds & registers ViT Prototype (PyFunc) model

Each file:
- Logs the model to MLflow
- Registers it in Model Registry
- Stores required JSON artifacts

🔹 Artifacts (artifacts/)
File	Purpose
class_to_idx.json	Class → index mapping
class_to_idx_ViT.json	ViT label mapping
category_to_idx.json	Category mapping
prototype_logic.json	Prototype similarity logic
feature_extractor.json	Embedding configuration
per_class_stats.json	Prototype statistics
ray_config.json	Ray runtime config

These are automatically loaded by MLflow during serving.

🔹 Serving File (MOST IMPORTANT)
serve_all_models.py

This file:
- Loads all models from MLflow Registry
- Uses Ray Serve + FastAPI
- Creates one unified service
- Exposes APIs for all models
- Handles PyTorch & PyFunc models safely
👉 You only need to run this file to start everything.

🔹 MLflow Files
File/Folder	    Purpose
mlruns/	        MLflow run data & artifacts
mlflow.db	    MLflow tracking database

▶️ How to Run the Project
Step 1️⃣ Start MLflow UI (Optional but Recommended)
    mlflow ui

Open:
    http://127.0.0.1:5000

🔹 Step 2: Run Model Training / Registration Files (MANDATORY)

You must run the model scripts at least once:
    python models/ResNet1_mlflow.py
    python models/ResNet2_mlflow.py
    python models/vit_mlflow.py
    python models/category_vit_mlflow.py
    python models/vit_prototype_builder.py

🔹 Step 3: Promote Models to Production
If your serving code uses:
    models:/ModelName@production

Then you must set the alias:
    MLflow UI → Models → Version → Add alias → production

(You only need to do this once.)

🔹 Step 4: Start Ray Serve (Model Hosting)
Now run:
    ray stop --force
    python serve_all_models.py

This will:
- Load models from MLflow Registry
- Download artifacts automatically
- Start FastAPI + Ray Serve

🔹 Step 5: Test via Swagger UI

Open:
    http://127.0.0.1:8050/docs
Upload images and test all models 🎉

✅ One-Line Mental Model
- MLflow UI = Dashboard
- Model scripts = Registration
- Ray Serve = Hosting
- Swagger = Testing