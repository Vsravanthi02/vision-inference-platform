import os
import random
import json
import copy
import time
import math
from typing import List, Tuple, Optional, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.optim import lr_scheduler
from PIL import Image
from torchvision import transforms
import timm
from collections import defaultdict

"""
Category-Based Chart Type Classifier - ENHANCED VERSION
Maps individual chart types to higher-level categories for training
"""

# ========== CONFIG ==========
# Paths
CHARTS_DIR = r"/home/roger/internship/week 5/charts_selected"
MAPPING_JSON = r"/home/roger/internship/week 5/vit/chart_to_category_mapping.json"
OUTPUT_DIR = r"/home/roger/internship/week 5/model/Training/Outputs/Category"
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "chart_category_vit_model.pt")
CATEGORY_INDEX_PATH = os.path.join(OUTPUT_DIR, "category_to_idx.json")
CHART_TO_CATEGORY_SAVE = os.path.join(OUTPUT_DIR, "chart_to_category_used.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Training config (8GB VRAM friendly)
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-5
VAL_SPLIT = 0.2
RANDOM_SEED = 42
IMG_SIZE = 288

# Precision enhancements
USE_AMP = True
GRADIENT_ACCUMULATION_STEPS = 4  # effective batch = 8*4 = 32
EARLY_STOPPING_PATIENCE = 7
LABEL_SMOOTHING = 0.1
USE_MIXUP = True
MIXUP_ALPHA = 0.2

# Balancing: 'sampler' | 'loss' | 'none'
BALANCE_MODE = 'sampler'

# Model & Schedule
MODEL_NAME = "vit_base_patch16_224"
WARMUP_EPOCHS = 3

# EMA & TTA
USE_EMA = True
EMA_DECAY = 0.999
USE_TTA = True
TTA_MAX_OPS = 4  # 1=identity, 2=+hflip, 3=+vflip, 4=+rot90
TTA_SEQUENTIAL = False

# Performance
DETERMINISTIC = False
PERSISTENT_WORKERS = False
LOG_EVERY_FRACTION = 0.1
SHOW_GPU_MEM = True
LOG_GRAD_NORM = False

# Resume (set to checkpoint path to resume)
RESUME_PATH = None


# ========== UTILS ==========
def fmt_time(sec: float) -> str:
    """Format seconds into human-readable time"""
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{int(m)}m{int(s):02d}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h{int(m):02d}m{int(s):02d}s"


def gpu_mem_str() -> str:
    """Get GPU memory usage string"""
    if not (torch.cuda.is_available() and SHOW_GPU_MEM):
        return ""
    alloc = torch.cuda.memory_allocated() / (1024**3)
    reserv = torch.cuda.memory_reserved() / (1024**3)
    return f" | VRAM {alloc:.2f}G/{reserv:.2f}G"


# ========== SEED & DEVICE ==========
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed_all(RANDOM_SEED)
    print(f"🟢 GPU detected: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("🟡 No CUDA GPU detected — using CPU")

torch.backends.cudnn.benchmark = not DETERMINISTIC
torch.backends.cudnn.deterministic = DETERMINISTIC

def _seed_worker(worker_id):
    np.random.seed(RANDOM_SEED + worker_id)
    random.seed(RANDOM_SEED + worker_id)

_generator = torch.Generator()
_generator.manual_seed(RANDOM_SEED)


# ========== LOAD MAPPINGS ==========
def load_chart_to_category_mapping(json_path):
    """Load the chart type to category mapping"""
    with open(json_path, 'r', encoding='utf-8') as f:
        mapping = json.load(f)
    print(f"📋 Loaded mapping for {len(mapping)} chart types")
    return mapping


# ========== DATASET ANALYSIS ==========
def analyze_dataset_structure(root_dir, chart_to_category):
    """
    Analyze the dataset structure and map folders to categories
    """
    chart_folders = []
    missing_mappings = []
    category_to_charts = defaultdict(list)
    
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            chart_folders.append(item)
            
            if item in chart_to_category:
                category = chart_to_category[item]
                category_to_charts[category].append(item)
            else:
                missing_mappings.append(item)
                print(f"⚠️  Warning: No mapping found for folder '{item}'")
    
    print(f"\n📊 Dataset Structure Analysis:")
    print(f"   Total chart folders: {len(chart_folders)}")
    print(f"   Mapped to categories: {len(chart_folders) - len(missing_mappings)}")
    print(f"   Missing mappings: {len(missing_mappings)}")
    print(f"\n🎯 Categories found: {len(category_to_charts)}")
    
    for category, charts in sorted(category_to_charts.items()):
        print(f"   - {category}: {len(charts)} chart types")
    
    if missing_mappings:
        print(f"\n⚠️  Unmapped folders: {missing_mappings}")
    
    return category_to_charts, chart_folders, missing_mappings


# ========== IMAGE VALIDATOR ==========
def is_image_valid(path):
    """Validate image file"""
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path)
        img.load()
        return True
    except Exception:
        return False


# ========== CUSTOM DATASET ==========
class CategoryChartDataset(Dataset):
    """Dataset that maps chart images to their categories"""
    
    def __init__(self, root_dir, chart_to_category, category_to_idx, transform=None):
        self.root_dir = root_dir
        self.chart_to_category = chart_to_category
        self.category_to_idx = category_to_idx
        self.transform = transform
        self.samples = []
        self.targets = []
        
        self._load_samples()
    
    def _load_samples(self):
        """Scan directories and build sample list"""
        print("📁 Loading dataset samples...")
        skipped = 0
        
        for chart_type in os.listdir(self.root_dir):
            chart_path = os.path.join(self.root_dir, chart_type)
            
            if not os.path.isdir(chart_path):
                continue
            
            if chart_type not in self.chart_to_category:
                skipped += 1
                continue
            
            category = self.chart_to_category[chart_type]
            category_idx = self.category_to_idx[category]
            
            for img_file in os.listdir(chart_path):
                img_path = os.path.join(chart_path, img_file)
                
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    if is_image_valid(img_path):
                        self.samples.append(img_path)
                        self.targets.append(category_idx)
        
        print(f"✅ Loaded {len(self.samples)} images")
        print(f"   Skipped {skipped} unmapped chart types")
        
        # Distribution
        category_counts = defaultdict(int)
        for target in self.targets:
            category_name = [k for k, v in self.category_to_idx.items() if v == target][0]
            category_counts[category_name] += 1
        
        print(f"\n📊 Category distribution:")
        for cat, count in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"   {cat}: {count} images")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        target = self.targets[idx]
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        return img, target


# ========== AUGMENTATION ==========
class RandAugment:
    """Simplified RandAugment for charts"""
    def __init__(self, n=2, m=9):
        self.n = n
        self.m = m
        self.ops = [
            transforms.ColorJitter(0.3, 0.3, 0.3),
            transforms.GaussianBlur(kernel_size=3),
            transforms.RandomAdjustSharpness(2.0),
            transforms.RandomAutocontrast(),
            transforms.RandomEqualize(),
        ]
        
    def __call__(self, img):
        for op in random.sample(self.ops, k=min(self.n, len(self.ops))):
            if random.random() < 0.5:
                img = op(img)
        return img


# ========== MIXUP ==========
def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation"""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


# ========== STRATIFIED SPLIT ==========
def stratified_split(targets: np.ndarray, val_ratio: float, seed: int):
    """Stratified train/val split"""
    try:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(sss.split(np.arange(len(targets)), targets))
        return train_idx.tolist(), val_idx.tolist()
    except Exception:
        # Fallback
        rng = random.Random(seed)
        by_class = {}
        for i, y in enumerate(targets):
            by_class.setdefault(y, []).append(i)
        train_idx, val_idx = [], []
        for y, idxs in by_class.items():
            rng.shuffle(idxs)
            k = int((1.0 - val_ratio) * len(idxs))
            train_idx.extend(idxs[:k])
            val_idx.extend(idxs[k:])
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
        return train_idx, val_idx


# ========== SUBSET WRAPPER ==========
class SubsetWithTransform(Dataset):
    """Subset with transform application"""
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img_path = self.dataset.samples[self.indices[idx]]
        target = self.dataset.targets[self.indices[idx]]
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        return img, target


# ========== TTA ==========
@torch.no_grad()
def tta_predict(model: nn.Module, x: torch.Tensor, max_ops: int = 4, sequential: bool = False):
    """Test-Time Augmentation - average logits"""
    if sequential:
        out = model(x)
        count = 1
        if max_ops >= 2:
            out = out + model(torch.flip(x, dims=[-1]))
            count += 1
        if max_ops >= 3:
            out = out + model(torch.flip(x, dims=[-2]))
            count += 1
        if max_ops >= 4 and x.shape[-1] == x.shape[-2]:
            out = out + model(torch.rot90(x, k=1, dims=[-2, -1]))
            count += 1
        return out / count
    else:
        outs = [model(x)]
        if max_ops >= 2:
            outs.append(model(torch.flip(x, dims=[-1])))
        if max_ops >= 3:
            outs.append(model(torch.flip(x, dims=[-2])))
        if max_ops >= 4 and x.shape[-1] == x.shape[-2]:
            outs.append(model(torch.rot90(x, k=1, dims=[-2, -1])))
        return torch.mean(torch.stack(outs, dim=0), dim=0)


# ========== MAIN ==========
def main():
    total_start = time.perf_counter()
    
    print("=" * 70)
    print("CATEGORY-BASED CHART CLASSIFIER TRAINING - ENHANCED")
    print("=" * 70)
    print(f"Data dir           : {CHARTS_DIR}")
    print(f"Output dir         : {OUTPUT_DIR}")
    print(f"Model              : {MODEL_NAME} @ {IMG_SIZE}x{IMG_SIZE}")
    print(f"Batch / Accum      : {BATCH_SIZE} / x{GRADIENT_ACCUMULATION_STEPS}")
    print(f"LR / Schedule      : {LEARNING_RATE:.1e} / warmup({WARMUP_EPOCHS})+cosine")
    print(f"AMP / EMA / TTA    : {USE_AMP} / {USE_EMA} / {USE_TTA}")
    print(f"Balancing          : {BALANCE_MODE}")
    print("=" * 70 + "\n")
    
    stage_t0 = time.perf_counter()
    
    # Load chart-to-category mapping
    chart_to_category = load_chart_to_category_mapping(MAPPING_JSON)
    
    # Analyze dataset structure
    category_to_charts, chart_folders, missing = analyze_dataset_structure(
        CHARTS_DIR, chart_to_category
    )
    
    # Create category index mapping
    unique_categories = sorted(set(chart_to_category.values()))
    category_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
    idx_to_category = {idx: cat for cat, idx in category_to_idx.items()}
    num_classes = len(category_to_idx)
    
    print(f"\n🎯 Training on {num_classes} categories:")
    for cat, idx in sorted(category_to_idx.items(), key=lambda x: x[1]):
        print(f"   [{idx}] {cat}")
    
    # Save mappings
    with open(CATEGORY_INDEX_PATH, 'w', encoding='utf-8') as f:
        json.dump(category_to_idx, f, indent=2)
    print(f"\n💾 Category mapping: {CATEGORY_INDEX_PATH}")
    
    with open(CHART_TO_CATEGORY_SAVE, 'w', encoding='utf-8') as f:
        json.dump(chart_to_category, f, indent=2)
    print(f"💾 Chart-to-category: {CHART_TO_CATEGORY_SAVE}")
    
    # Create dataset
    print(f"\n📂 Loading dataset from: {CHARTS_DIR}")
    full_dataset = CategoryChartDataset(
        root_dir=CHARTS_DIR,
        chart_to_category=chart_to_category,
        category_to_idx=category_to_idx,
        transform=None
    )
    
    stage_t1 = time.perf_counter()
    print(f"📦 Dataset loaded in {fmt_time(stage_t1 - stage_t0)}{gpu_mem_str()}")
    
    # Calculate class weights
    targets = np.array(full_dataset.targets)
    class_counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    class_weights = (1.0 / (class_counts + 1e-6))
    class_weights *= (num_classes / class_weights.sum())
    class_weights_tensor = torch.as_tensor(class_weights, dtype=torch.float, device=device)
    
    print(f"\n⚖️  Class weights:")
    for idx, weight in enumerate(class_weights):
        print(f"   {idx_to_category[idx]}: {weight:.3f} (n={int(class_counts[idx])})")
    
    # Stratified split
    split_t0 = time.perf_counter()
    train_indices, val_indices = stratified_split(targets, VAL_SPLIT, RANDOM_SEED)
    split_t1 = time.perf_counter()
    print(f"\n🔀 Split in {fmt_time(split_t1 - split_t0)} | Train: {len(train_indices)} | Val: {len(val_indices)}")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        RandAugment(n=2, m=9),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
    
    # Create subsets
    train_dataset = SubsetWithTransform(full_dataset, train_indices, train_transform)
    val_dataset = SubsetWithTransform(full_dataset, val_indices, val_transform)
    
    # Sampler / weights
    if BALANCE_MODE == 'sampler':
        train_labels = targets[train_indices].tolist()
        sample_weights = [class_weights[y] for y in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)
        shuffle_flag = False
        loss_weight = None
    elif BALANCE_MODE == 'loss':
        sampler = None
        shuffle_flag = True
        loss_weight = class_weights_tensor
    else:
        sampler = None
        shuffle_flag = True
        loss_weight = None
    
    # Data loaders
    num_workers = min(4, os.cpu_count() or 1)
    pin_memory_flag = (device.type == "cuda")
    
    loader_t0 = time.perf_counter()
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=shuffle_flag, sampler=sampler,
        num_workers=num_workers, pin_memory=pin_memory_flag, drop_last=True,
        worker_init_fn=_seed_worker if DETERMINISTIC else None,
        generator=_generator if DETERMINISTIC else None,
        persistent_workers=PERSISTENT_WORKERS
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory_flag,
        worker_init_fn=_seed_worker if DETERMINISTIC else None,
        generator=_generator if DETERMINISTIC else None,
        persistent_workers=PERSISTENT_WORKERS
    )
    loader_t1 = time.perf_counter()
    print(f"\n🧰 DataLoaders in {fmt_time(loader_t1 - loader_t0)} | "
          f"train: {len(train_loader)} | val: {len(val_loader)}{gpu_mem_str()}")
    
    # Model
    print(f"\n🤖 Loading model: {MODEL_NAME}...")
    model_t0 = time.perf_counter()
    try:
        model = timm.create_model(
            MODEL_NAME, pretrained=True, num_classes=num_classes,
            drop_rate=0.1, drop_path_rate=0.1, img_size=IMG_SIZE
        )
        # Gradient checkpointing for memory
        try:
            if hasattr(model, "set_grad_checkpointing"):
                model.set_grad_checkpointing(True)
                print("✅ Gradient checkpointing enabled")
        except Exception:
            pass
        
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        model_t1 = time.perf_counter()
        print(f"✅ Model: {params_m:.2f}M params | {fmt_time(model_t1 - model_t0)}{gpu_mem_str()}")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        return
    
    model = model.to(device)
    
    # EMA
    ema_model = None
    if USE_EMA:
        from torch.optim.swa_utils import AveragedModel
        ema_model = AveragedModel(model, avg_fn=lambda avg, new, n: EMA_DECAY * avg + (1.0 - EMA_DECAY) * new)
    
    # Loss / Optimizer / Scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING, weight=loss_weight)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.05, betas=(0.9, 0.999))
    
    # Update-based scheduler
    updates_per_epoch = (len(train_loader) + GRADIENT_ACCUMULATION_STEPS - 1) // GRADIENT_ACCUMULATION_STEPS
    total_updates = EPOCHS * updates_per_epoch
    warmup_updates = WARMUP_EPOCHS * updates_per_epoch
    
    def lr_lambda(update_idx):
        if update_idx < warmup_updates:
            return float(update_idx) / max(1, warmup_updates)
        progress = (update_idx - warmup_updates) / max(1, (total_updates - warmup_updates))
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")
    
    # Resume
    best_val_acc = 0.0
    start_epoch = 1
    if RESUME_PATH and os.path.exists(RESUME_PATH):
        try:
            ckpt = torch.load(RESUME_PATH, map_location=device)
            model.load_state_dict(ckpt.get("raw_model_state", ckpt["state_dict"]))
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if USE_AMP and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            if USE_EMA and ema_model and ckpt.get("state_dict"):
                ema_model.load_state_dict(ckpt["state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_acc = ckpt.get("metrics", {}).get("best_val_acc", 0.0)
            print(f"✅ Resumed from epoch {start_epoch-1} (best: {best_val_acc:.2f}%)")
        except Exception as e:
            print(f"⚠️ Resume failed: {e}")
    
    # Training
    print(f"\n🧮 Updates/epoch: {updates_per_epoch}, total: {total_updates}, warmup: {warmup_updates}\n")
    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    
    global_update = 0
    patience_counter = 0
    best_ckpt = None
    start_time = time.perf_counter()
    
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_sum, train_correct, accum = 0.0, 0, 0
        data_time_sum, iter_time_sum = 0.0, 0.0
        optimizer.zero_grad(set_to_none=True)
        
        log_every = max(1, int(len(train_loader) * LOG_EVERY_FRACTION))
        print(f"🔁 Epoch {epoch}/{EPOCHS} — {len(train_loader)} iters, log every {log_every}{gpu_mem_str()}")
        
        last_end = time.perf_counter()
        
        for batch_idx, (inputs_cpu, labels_cpu) in enumerate(train_loader):
            now = time.perf_counter()
            data_time = now - last_end
            data_time_sum += data_time
            
            inputs = inputs_cpu.to(device, non_blocking=True)
            labels = labels_cpu.to(device, non_blocking=True)
            
            use_mix = USE_MIXUP and (random.random() < 0.5)
            if use_mix:
                inputs, y_a, y_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
            
            iter_t0 = time.perf_counter()
            if USE_AMP and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = mixup_criterion(criterion, outputs, y_a, y_b, lam) if use_mix else criterion(outputs, labels)
                    loss = loss / GRADIENT_ACCUMULATION_STEPS
                scaler.scale(loss).backward()
            else:
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam) if use_mix else criterion(outputs, labels)
                loss = loss / GRADIENT_ACCUMULATION_STEPS
                loss.backward()
            
            accum += 1
            step_now = (accum == GRADIENT_ACCUMULATION_STEPS)
            last_grad_norm = None
            
            if step_now:
                if USE_AMP and device.type == "cuda":
                    scaler.unscale_(optimizer)
                    last_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if LOG_GRAD_NORM and torch.isfinite(last_grad_norm) and last_grad_norm.item() > 1.0:
                        print(f"[clip] grad_norm={last_grad_norm.item():.2f}")
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    last_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if LOG_GRAD_NORM and torch.isfinite(last_grad_norm) and last_grad_norm.item() > 1.0:
                        print(f"[clip] grad_norm={last_grad_norm.item():.2f}")
                    optimizer.step()
                
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_update += 1
                accum = 0
                
                if USE_EMA and ema_model:
                    ema_model.update_parameters(model)
            
            # Metrics
            train_loss_sum += loss.item() * inputs.size(0) * GRADIENT_ACCUMULATION_STEPS
            preds = outputs.argmax(dim=1)
            if use_mix:
                train_correct += (lam * (preds == y_a).float() + (1.0 - lam) * (preds == y_b).float()).sum().item()
            else:
                train_correct += (preds == labels).sum().item()
            
            iter_t1 = time.perf_counter()
            iter_time = iter_t1 - iter_t0
            iter_time_sum += iter_time
            last_end = iter_t1
            
            # Periodic log
            if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == len(train_loader):
                elapsed_epoch = time.perf_counter() - epoch_start
                avg_iter = elapsed_epoch / (batch_idx + 1)
                remaining = (len(train_loader) - (batch_idx + 1)) * avg_iter
                imgs_done = (batch_idx + 1) * BATCH_SIZE
                ips = imgs_done / elapsed_epoch if elapsed_epoch > 0 else 0.0
                lr_now = optimizer.param_groups[0]['lr']
                
                print(
                    f"  [{epoch:02d} {batch_idx+1:4d}/{len(train_loader):4d}] "
                    f"data {data_time:.3f}s | iter {iter_time:.3f}s | "
                    f"ETA {fmt_time(remaining)} | LR {lr_now:.2e} | {ips:.1f}img/s{gpu_mem_str()}"
                )
        
        train_loss = train_loss_sum / len(train_dataset)
        train_acc = 100.0 * train_correct / len(train_dataset)
        
        # Validation
        val_t0 = time.perf_counter()
        eval_model = ema_model if (USE_EMA and ema_model) else model
        eval_model.eval()
        
        val_loss_sum, val_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                if USE_AMP and device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        outputs = tta_predict(eval_model, inputs, TTA_MAX_OPS, TTA_SEQUENTIAL) if USE_TTA else eval_model(inputs)
                        loss = criterion(outputs, labels)
                else:
                    outputs = tta_predict(eval_model, inputs, TTA_MAX_OPS, TTA_SEQUENTIAL) if USE_TTA else eval_model(inputs)
                    loss = criterion(outputs, labels)
                
                val_loss_sum += loss.item() * inputs.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
        
        val_t1 = time.perf_counter()
        val_loss = val_loss_sum / len(val_dataset)
        val_acc = 100.0 * val_correct / len(val_dataset)
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.perf_counter() - epoch_start
        
        # Check improvement
        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            state_to_save = (eval_model.module if hasattr(eval_model, "module") else eval_model).state_dict()
            best_ckpt = {
                "epoch": epoch,
                "state_dict": state_to_save,
                "raw_model_state": model.state_dict(),
                "ema": USE_EMA,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if USE_AMP else None,
                "category_to_idx": category_to_idx,
                "chart_to_category": chart_to_category,
                "config": {
                    "MODEL_NAME": MODEL_NAME, "IMG_SIZE": IMG_SIZE,
                    "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                    "accum": GRADIENT_ACCUMULATION_STEPS, "lr": LEARNING_RATE,
                    "use_mixup": USE_MIXUP, "label_smoothing": LABEL_SMOOTHING,
                    "BALANCE_MODE": BALANCE_MODE, "USE_TTA": USE_TTA,
                    "TTA_MAX_OPS": TTA_MAX_OPS, "USE_EMA": USE_EMA, "EMA_DECAY": EMA_DECAY,
                },
                "metrics": {"best_val_acc": best_val_acc}
            }
            patience_counter = 0
            save_marker = "🎯 NEW BEST!"
        else:
            patience_counter += 1
            save_marker = ""
        
        print(
            f"✅ Epoch {epoch}/{EPOCHS} | "
            f"Train {train_loss:.4f}/{train_acc:.2f}% | "
            f"Val {val_loss:.4f}/{val_acc:.2f}% | "
            f"LR {current_lr:.2e} | "
            f"Data {fmt_time(data_time_sum)} | Iter {fmt_time(iter_time_sum)} | "
            f"Val {fmt_time(val_t1 - val_t0)} | "
            f"Epoch {fmt_time(epoch_time)} {save_marker}{gpu_mem_str()}"
        )
        
        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n⏹️  Early stopping at epoch {epoch} (patience {EARLY_STOPPING_PATIENCE})")
            break
    
    # Training complete
    total_mins = (time.perf_counter() - start_time) / 60.0
    print(f"\n⏱️ Training time: {total_mins:.2f} minutes")
    print(f"⏱️ Total script time: {fmt_time(time.perf_counter() - total_start)}")
    
    # Per-class validation metrics
    print("\n" + "=" * 70)
    print("PER-CATEGORY VALIDATION ACCURACY")
    print("=" * 70)
    eval_model = ema_model if (USE_EMA and ema_model) else model
    eval_model.eval()
    
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = tta_predict(eval_model, inputs, TTA_MAX_OPS, TTA_SEQUENTIAL) if USE_TTA else eval_model(inputs)
            preds = logits.argmax(dim=1)
            
            for c in range(num_classes):
                mask = (labels == c)
                class_correct[c] += (preds[mask] == labels[mask]).sum().item()
                class_total[c] += mask.sum().item()
    
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = 100.0 * class_correct[c] / class_total[c]
            print(f"  {idx_to_category[c]:40s}: {acc:5.2f}% ({int(class_total[c])} samples)")
    
    # Save best checkpoint
    if best_ckpt is not None:
        try:
            torch.save(best_ckpt, MODEL_SAVE_PATH)
            print(f"\n💾 Saved checkpoint: {MODEL_SAVE_PATH}")
            print(f"🎯 Best validation accuracy: {best_val_acc:.2f}%")
            print(f"   Weights: {'EMA' if USE_EMA else 'raw'}")
        except Exception as e:
            print(f"❌ Failed to save: {e}")
    else:
        print("⚠️ No checkpoint saved (no improvement)")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    import torch.multiprocessing
    torch.multiprocessing.freeze_support()
    main()