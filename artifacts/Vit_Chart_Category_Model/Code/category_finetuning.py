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
Fine-Tuning Script for Category Chart Classifier
Supports:
1. Adding new categories to existing model
2. Adding new chart types to existing categories
3. Full fine-tuning or layer-freezing strategies
"""

# ========== CONFIG ==========
# Paths
PRETRAINED_MODEL_PATH = r"D:\Tablue\Model_Training\model\Training\Outputs\Category\chart_category_vit_model.pt"
NEW_CHARTS_DIR = r"D:\Tablue\Model_Training\Images\new_charts"  # New data to add
NEW_MAPPING_JSON = r"D:\Tablue\Model_Training\new_chart_to_category_mapping.json"  # Mapping for new data
OUTPUT_DIR = r"D:\Tablue\Model_Training\model\Training\Outputs\Category_Finetuned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fine-tuning strategy
FINE_TUNE_MODE = "full"  # Options: "full", "head_only", "partial_unfreeze"
UNFREEZE_LAST_N_BLOCKS = 4  # For "partial_unfreeze" mode

# Combine with old data? (recommended for preventing catastrophic forgetting)
USE_OLD_DATA = True
OLD_CHARTS_DIR = r"D:\Tablue\Model_Training\Images\charts_selected\charts_selected"
SAMPLE_OLD_DATA_RATIO = 0.5  # Use 50% of old data (set to 1.0 for all old data)

# Training config (lighter for fine-tuning)
BATCH_SIZE = 8
EPOCHS = 15  # Fewer epochs for fine-tuning
LEARNING_RATE = 5e-6  # Lower LR for fine-tuning (1/2 of original)
VAL_SPLIT = 0.2
RANDOM_SEED = 42
IMG_SIZE = 288

# Precision enhancements
USE_AMP = True
GRADIENT_ACCUMULATION_STEPS = 4
EARLY_STOPPING_PATIENCE = 5  # More aggressive early stopping
LABEL_SMOOTHING = 0.1
USE_MIXUP = True
MIXUP_ALPHA = 0.2
BALANCE_MODE = 'sampler'

# Model & Schedule
MODEL_NAME = "vit_base_patch16_224"
WARMUP_EPOCHS = 2  # Shorter warmup

# EMA & TTA
USE_EMA = True
EMA_DECAY = 0.999
USE_TTA = True
TTA_MAX_OPS = 4
TTA_SEQUENTIAL = False

# Performance
DETERMINISTIC = False
PERSISTENT_WORKERS = False
LOG_EVERY_FRACTION = 0.1
SHOW_GPU_MEM = True
LOG_GRAD_NORM = False

# Output paths
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "chart_category_vit_finetuned.pt")
CATEGORY_INDEX_PATH = os.path.join(OUTPUT_DIR, "category_to_idx_finetuned.json")
CHART_TO_CATEGORY_SAVE = os.path.join(OUTPUT_DIR, "chart_to_category_finetuned.json")


# ========== UTILS ==========
def fmt_time(sec: float) -> str:
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{int(m)}m{int(s):02d}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h{int(m):02d}m{int(s):02d}s"

def gpu_mem_str() -> str:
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
    print(f"🟢 GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("🟡 CPU mode")

torch.backends.cudnn.benchmark = not DETERMINISTIC
torch.backends.cudnn.deterministic = DETERMINISTIC

def _seed_worker(worker_id):
    np.random.seed(RANDOM_SEED + worker_id)
    random.seed(RANDOM_SEED + worker_id)

_generator = torch.Generator()
_generator.manual_seed(RANDOM_SEED)


# ========== LOAD MAPPINGS ==========
def load_mapping(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def merge_mappings(old_mapping, new_mapping):
    """Merge old and new chart-to-category mappings"""
    merged = old_mapping.copy()
    
    # Add new mappings
    for chart_type, category in new_mapping.items():
        if chart_type in merged and merged[chart_type] != category:
            print(f"⚠️  Conflict: {chart_type} mapped to {merged[chart_type]} (old) and {category} (new)")
            print(f"   Using new mapping: {category}")
        merged[chart_type] = category
    
    return merged


# ========== IMAGE VALIDATOR ==========
def is_image_valid(path):
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path)
        img.load()
        return True
    except Exception:
        return False


# ========== DATASET ==========
class CategoryChartDataset(Dataset):
    def __init__(self, root_dir, chart_to_category, category_to_idx, transform=None, sample_ratio=1.0):
        self.root_dir = root_dir
        self.chart_to_category = chart_to_category
        self.category_to_idx = category_to_idx
        self.transform = transform
        self.sample_ratio = sample_ratio
        self.samples = []
        self.targets = []
        self._load_samples()
    
    def _load_samples(self):
        print(f"📁 Loading from: {self.root_dir}")
        skipped = 0
        
        for chart_type in os.listdir(self.root_dir):
            chart_path = os.path.join(self.root_dir, chart_type)
            
            if not os.path.isdir(chart_path):
                continue
            
            if chart_type not in self.chart_to_category:
                skipped += 1
                continue
            
            category = self.chart_to_category[chart_type]
            
            # Handle new categories
            if category not in self.category_to_idx:
                print(f"⚠️  Warning: Category '{category}' for chart '{chart_type}' not in index")
                continue
            
            category_idx = self.category_to_idx[category]
            
            # Collect all images
            all_images = []
            for img_file in os.listdir(chart_path):
                img_path = os.path.join(chart_path, img_file)
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    if is_image_valid(img_path):
                        all_images.append(img_path)
            
            # Sample if needed
            if self.sample_ratio < 1.0 and len(all_images) > 0:
                num_samples = max(1, int(len(all_images) * self.sample_ratio))
                all_images = random.sample(all_images, num_samples)
            
            for img_path in all_images:
                self.samples.append(img_path)
                self.targets.append(category_idx)
        
        print(f"   Loaded {len(self.samples)} images (skipped {skipped} unmapped)")
    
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
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


# ========== STRATIFIED SPLIT ==========
def stratified_split(targets: np.ndarray, val_ratio: float, seed: int):
    try:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx, val_idx = next(sss.split(np.arange(len(targets)), targets))
        return train_idx.tolist(), val_idx.tolist()
    except Exception:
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


# ========== MODEL FREEZING STRATEGIES ==========
def freeze_model_layers(model, mode="full", unfreeze_last_n=4):
    """
    Freeze model layers based on strategy
    
    Args:
        mode: "full" (train all), "head_only" (only classifier), 
              "partial_unfreeze" (last N blocks + head)
        unfreeze_last_n: Number of blocks to unfreeze in partial mode
    """
    if mode == "full":
        print("🔓 Full fine-tuning: All layers trainable")
        for param in model.parameters():
            param.requires_grad = True
        return
    
    # Freeze all first
    for param in model.parameters():
        param.requires_grad = False
    
    if mode == "head_only":
        print("🔒 Head-only training: Only classifier trainable")
        # Unfreeze classifier head
        if hasattr(model, 'head'):
            for param in model.head.parameters():
                param.requires_grad = True
        elif hasattr(model, 'fc'):
            for param in model.fc.parameters():
                param.requires_grad = True
    
    elif mode == "partial_unfreeze":
        print(f"🔓 Partial unfreeze: Last {unfreeze_last_n} blocks + head trainable")
        
        # Unfreeze classifier
        if hasattr(model, 'head'):
            for param in model.head.parameters():
                param.requires_grad = True
        elif hasattr(model, 'fc'):
            for param in model.fc.parameters():
                param.requires_grad = True
        
        # Unfreeze last N transformer blocks
        if hasattr(model, 'blocks'):
            total_blocks = len(model.blocks)
            start_idx = max(0, total_blocks - unfreeze_last_n)
            for i in range(start_idx, total_blocks):
                for param in model.blocks[i].parameters():
                    param.requires_grad = True
            print(f"   Unfroze blocks {start_idx} to {total_blocks-1}")
    
    # Count trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"   Trainable: {trainable/1e6:.2f}M / {total/1e6:.2f}M ({100*trainable/total:.1f}%)")


# ========== MAIN ==========
def main():
    total_start = time.perf_counter()
    
    print("=" * 70)
    print("FINE-TUNING CATEGORY CHART CLASSIFIER")
    print("=" * 70)
    print(f"Pretrained model   : {PRETRAINED_MODEL_PATH}")
    print(f"New data           : {NEW_CHARTS_DIR}")
    print(f"Fine-tune mode     : {FINE_TUNE_MODE}")
    print(f"Use old data       : {USE_OLD_DATA} (ratio: {SAMPLE_OLD_DATA_RATIO})")
    print(f"Output dir         : {OUTPUT_DIR}")
    print("=" * 70 + "\n")
    
    # ========== LOAD PRETRAINED MODEL ==========
    print("📦 Loading pretrained model...")
    try:
        ckpt = torch.load(PRETRAINED_MODEL_PATH, map_location=device)
        old_category_to_idx = ckpt.get("category_to_idx", {})
        old_chart_to_category = ckpt.get("chart_to_category", {})
        old_config = ckpt.get("config", {})
        
        print(f"✅ Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
        print(f"   Old categories: {len(old_category_to_idx)}")
        print(f"   Old chart types: {len(old_chart_to_category)}")
        
    except Exception as e:
        print(f"❌ Error loading pretrained model: {e}")
        return
    
    # ========== LOAD NEW MAPPINGS ==========
    print(f"\n📋 Loading new mappings from: {NEW_MAPPING_JSON}")
    try:
        new_chart_to_category = load_mapping(NEW_MAPPING_JSON)
        print(f"✅ New chart types: {len(new_chart_to_category)}")
    except Exception as e:
        print(f"❌ Error loading new mappings: {e}")
        return
    
    # ========== MERGE MAPPINGS ==========
    print("\n🔄 Merging old and new mappings...")
    merged_chart_to_category = merge_mappings(old_chart_to_category, new_chart_to_category)
    
    # Get all unique categories
    all_categories = sorted(set(merged_chart_to_category.values()))
    new_categories = set(all_categories) - set(old_category_to_idx.keys())
    
    print(f"\n📊 Category Analysis:")
    print(f"   Old categories: {len(old_category_to_idx)}")
    print(f"   New categories: {len(new_categories)}")
    print(f"   Total categories: {len(all_categories)}")
    
    if new_categories:
        print(f"\n   ✨ New categories to add:")
        for cat in sorted(new_categories):
            print(f"      - {cat}")
    
    # Create new category index
    merged_category_to_idx = {cat: idx for idx, cat in enumerate(all_categories)}
    idx_to_category = {idx: cat for cat, idx in merged_category_to_idx.items()}
    num_classes = len(merged_category_to_idx)
    
    print(f"\n🎯 Final category mapping ({num_classes} classes):")
    for idx, cat in sorted(idx_to_category.items()):
        marker = "NEW" if cat in new_categories else "OLD"
        print(f"   [{idx}] {cat} ({marker})")
    
    # Save merged mappings
    with open(CATEGORY_INDEX_PATH, 'w', encoding='utf-8') as f:
        json.dump(merged_category_to_idx, f, indent=2)
    with open(CHART_TO_CATEGORY_SAVE, 'w', encoding='utf-8') as f:
        json.dump(merged_chart_to_category, f, indent=2)
    print(f"\n💾 Saved merged mappings to: {OUTPUT_DIR}")
    
    # ========== CREATE DATASETS ==========
    print("\n📂 Creating datasets...")
    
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
    
    # Load new data
    new_dataset = CategoryChartDataset(
        root_dir=NEW_CHARTS_DIR,
        chart_to_category=merged_chart_to_category,
        category_to_idx=merged_category_to_idx,
        transform=None,
        sample_ratio=1.0
    )
    
    # Load old data if requested
    if USE_OLD_DATA and os.path.exists(OLD_CHARTS_DIR):
        print(f"\n📂 Loading old data (sampling ratio: {SAMPLE_OLD_DATA_RATIO})...")
        old_dataset = CategoryChartDataset(
            root_dir=OLD_CHARTS_DIR,
            chart_to_category=merged_chart_to_category,
            category_to_idx=merged_category_to_idx,
            transform=None,
            sample_ratio=SAMPLE_OLD_DATA_RATIO
        )
        
        # Combine datasets
        combined_samples = new_dataset.samples + old_dataset.samples
        combined_targets = new_dataset.targets + old_dataset.targets
        
        # Create combined dataset
        class CombinedDataset(Dataset):
            def __init__(self, samples, targets):
                self.samples = samples
                self.targets = targets
            def __len__(self):
                return len(self.samples)
            def __getitem__(self, idx):
                return self.samples[idx], self.targets[idx]
        
        full_dataset = CombinedDataset(combined_samples, combined_targets)
        print(f"✅ Combined dataset: {len(full_dataset)} images")
    else:
        full_dataset = new_dataset
        print(f"✅ Using only new data: {len(full_dataset)} images")
    
    # Class distribution
    targets = np.array(full_dataset.targets)
    class_counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    
    print(f"\n📊 Class distribution:")
    for idx in range(num_classes):
        if class_counts[idx] > 0:
            print(f"   {idx_to_category[idx]}: {int(class_counts[idx])} images")
    
    # Class weights
    class_weights = (1.0 / (class_counts + 1e-6))
    class_weights *= (num_classes / class_weights.sum())
    class_weights_tensor = torch.as_tensor(class_weights, dtype=torch.float, device=device)
    
    # Stratified split
    train_indices, val_indices = stratified_split(targets, VAL_SPLIT, RANDOM_SEED)
    print(f"\n🔀 Split: Train {len(train_indices)} | Val {len(val_indices)}")
    
    # Create subsets
    train_dataset = SubsetWithTransform(full_dataset, train_indices, train_transform)
    val_dataset = SubsetWithTransform(full_dataset, val_indices, val_transform)
    
    # Sampler
    if BALANCE_MODE == 'sampler':
        train_labels = targets[train_indices].tolist()
        sample_weights = [class_weights[y] for y in train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(train_dataset), replacement=True)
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
    
    # Loaders
    num_workers = min(4, os.cpu_count() or 1)
    pin_memory_flag = (device.type == "cuda")
    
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
    
    print(f"🧰 DataLoaders: train {len(train_loader)} | val {len(val_loader)}")
    
    # ========== CREATE MODEL ==========
    print(f"\n🤖 Creating model...")
    
    # Check if we need to expand the classifier head
    old_num_classes = len(old_category_to_idx)
    need_expansion = (num_classes > old_num_classes)
    
    if need_expansion:
        print(f"⚠️  Expanding classifier head: {old_num_classes} → {num_classes} classes")
    
    # Create model with new number of classes
    model = timm.create_model(
        MODEL_NAME, pretrained=False, num_classes=num_classes,
        drop_rate=0.1, drop_path_rate=0.1, img_size=IMG_SIZE
    )
    
    # Load pretrained weights
    if need_expansion:
        # Load all weights except the classifier head
        pretrained_state = ckpt.get("raw_model_state", ckpt["state_dict"])
        model_state = model.state_dict()
        
        # Filter out classifier weights
        filtered_state = {k: v for k, v in pretrained_state.items() 
                         if k in model_state and model_state[k].shape == v.shape}
        
        missing_keys = set(model_state.keys()) - set(filtered_state.keys())
        print(f"   Loaded {len(filtered_state)} layers, {len(missing_keys)} randomly initialized")
        
        model.load_state_dict(filtered_state, strict=False)
        print(f"   ✅ Loaded backbone weights, expanded head for new classes")
    else:
        # Load all weights directly
        model.load_state_dict(ckpt.get("raw_model_state", ckpt["state_dict"]), strict=True)
        print(f"   ✅ Loaded all pretrained weights")
    
    # Apply freezing strategy
    freeze_model_layers(model, FINE_TUNE_MODE, UNFREEZE_LAST_N_BLOCKS)
    
    # Gradient checkpointing
    try:
        if hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(True)
            print("✅ Gradient checkpointing enabled")
    except Exception:
        pass
    
    model = model.to(device)
    
    # EMA
    ema_model = None
    if USE_EMA:
        from torch.optim.swa_utils import AveragedModel
        ema_model = AveragedModel(model, avg_fn=lambda avg, new, n: EMA_DECAY * avg + (1.0 - EMA_DECAY) * new)
    
    # Loss / Optimizer / Scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING, weight=loss_weight)
    
    # Only optimize trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=0.05, betas=(0.9, 0.999))
    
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
    
    # ========== TRAINING LOOP ==========
    print("\n" + "=" * 70)
    print("STARTING FINE-TUNING")
    print("=" * 70)
    
    best_val_acc = 0.0
    patience_counter = 0
    best_ckpt = None
    start_time = time.perf_counter()
    
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_sum, train_correct, accum = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        
        log_every = max(1, int(len(train_loader) * LOG_EVERY_FRACTION))
        print(f"\n🔁 Epoch {epoch}/{EPOCHS}{gpu_mem_str()}")
        
        for batch_idx, (inputs_cpu, labels_cpu) in enumerate(train_loader):
            inputs = inputs_cpu.to(device, non_blocking=True)
            labels = labels_cpu.to(device, non_blocking=True)
            
            use_mix = USE_MIXUP and (random.random() < 0.5)
            if use_mix:
                inputs, y_a, y_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
            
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
            
            if step_now:
                if USE_AMP and device.type == "cuda":
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                accum = 0
                
                if USE_EMA and ema_model:
                    ema_model.update_parameters(model)
            
            train_loss_sum += loss.item() * inputs.size(0) * GRADIENT_ACCUMULATION_STEPS
            preds = outputs.argmax(dim=1)
            if use_mix:
                train_correct += (lam * (preds == y_a).float() + (1.0 - lam) * (preds == y_b).float()).sum().item()
            else:
                train_correct += (preds == labels).sum().item()
            
            if (batch_idx + 1) % log_every == 0 or (batch_idx + 1) == len(train_loader):
                lr_now = optimizer.param_groups[0]['lr']
                print(f"  [{epoch:02d} {batch_idx+1:4d}/{len(train_loader):4d}] LR {lr_now:.2e}{gpu_mem_str()}")
        
        train_loss = train_loss_sum / len(train_dataset)
        train_acc = 100.0 * train_correct / len(train_dataset)
        
        # Validation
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
        
        val_loss = val_loss_sum / len(val_dataset)
        val_acc = 100.0 * val_correct / len(val_dataset)
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.perf_counter() - epoch_start
        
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
                "category_to_idx": merged_category_to_idx,
                "chart_to_category": merged_chart_to_category,
                "config": {
                    "MODEL_NAME": MODEL_NAME, "IMG_SIZE": IMG_SIZE,
                    "batch_size": BATCH_SIZE, "epochs": EPOCHS,
                    "accum": GRADIENT_ACCUMULATION_STEPS, "lr": LEARNING_RATE,
                    "use_mixup": USE_MIXUP, "label_smoothing": LABEL_SMOOTHING,
                    "BALANCE_MODE": BALANCE_MODE, "USE_TTA": USE_TTA,
                    "TTA_MAX_OPS": TTA_MAX_OPS, "USE_EMA": USE_EMA, "EMA_DECAY": EMA_DECAY,
                    "fine_tune_mode": FINE_TUNE_MODE,
                    "old_model": PRETRAINED_MODEL_PATH,
                    "num_old_classes": old_num_classes,
                    "num_new_classes": num_classes,
                },
                "metrics": {"best_val_acc": best_val_acc},
                "fine_tuning_info": {
                    "pretrained_from": PRETRAINED_MODEL_PATH,
                    "old_categories": list(old_category_to_idx.keys()),
                    "new_categories": list(new_categories),
                    "fine_tune_mode": FINE_TUNE_MODE,
                }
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
            f"{fmt_time(epoch_time)} {save_marker}"
        )
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n⏹️  Early stopping at epoch {epoch}")
            break
    
    total_time = time.perf_counter() - start_time
    print(f"\n⏱️ Fine-tuning time: {fmt_time(total_time)}")
    
    # ========== PER-CATEGORY VALIDATION ==========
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
    
    print("\nValidation Accuracy by Category:")
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = 100.0 * class_correct[c] / class_total[c]
            marker = "NEW" if idx_to_category[c] in new_categories else "OLD"
            print(f"  [{marker}] {idx_to_category[c]:40s}: {acc:5.2f}% ({int(class_total[c])} samples)")
    
    # ========== SAVE CHECKPOINT ==========
    if best_ckpt is not None:
        try:
            torch.save(best_ckpt, MODEL_SAVE_PATH)
            print(f"\n💾 Saved fine-tuned model: {MODEL_SAVE_PATH}")
            print(f"🎯 Best validation accuracy: {best_val_acc:.2f}%")
            print(f"   Total categories: {num_classes}")
            print(f"   New categories added: {len(new_categories)}")
            print(f"   Fine-tune mode: {FINE_TUNE_MODE}")
        except Exception as e:
            print(f"❌ Failed to save: {e}")
    else:
        print("⚠️ No checkpoint saved")
    
    print("\n" + "=" * 70)
    print("FINE-TUNING COMPLETE!")
    print("=" * 70)
    
    # ========== SUMMARY ==========
    print("\n📊 Fine-Tuning Summary:")
    print(f"   Old model: {old_num_classes} categories")
    print(f"   New model: {num_classes} categories")
    print(f"   Added: {len(new_categories)} new categories")
    print(f"   Training strategy: {FINE_TUNE_MODE}")
    print(f"   Used old data: {USE_OLD_DATA}")
    print(f"   Best accuracy: {best_val_acc:.2f}%")
    print(f"   Training time: {fmt_time(total_time)}")
    
    if new_categories:
        print(f"\n   ✨ New categories:")
        for cat in sorted(new_categories):
            if class_total[merged_category_to_idx[cat]] > 0:
                acc = 100.0 * class_correct[merged_category_to_idx[cat]] / class_total[merged_category_to_idx[cat]]
                print(f"      - {cat}: {acc:.2f}%")


if __name__ == "__main__":
    import torch.multiprocessing
    torch.multiprocessing.freeze_support()
    main()