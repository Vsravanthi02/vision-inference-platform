import os, json, time, copy, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights
from torch.optim import lr_scheduler
from PIL import Image

# ========= CONFIG =========
data_dir = r"D:\Tablue\30_07_24\Training\Model\images\Charts"
model_path = "chart_model_finetuned2.pt"
fine_tuned_model_path = "chart_model_finetuned3.pt"
class_index_path = "class_to_idx.json"

num_classes = 31
batch_size = 32
epochs = 5
learning_rate = 1e-4          # safer for FT
val_split = 0.2
random_seed = 42
num_workers = 4               # set to 0 if you still see re-import prints on Windows

# ========= UTILS =========
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def is_image_valid(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

def to_clean_rgb(img: Image.Image) -> Image.Image:
    """
    Ensure 3-channel RGB. Handles paletted/alpha PNGs without raising the PIL warning.
    """
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    elif img.mode == "P":
        # convert paletted (possibly with transparency) → RGBA → composite → RGB
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    else:
        img = img.convert("RGB")
    return img

class SubsetWithTransform(Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        img = to_clean_rgb(img)
        if self.transform:
            img = self.transform(img)
        return img, label

def main():
    set_seeds(random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ Using device: {device}")

    # Load dataset (no transform here; we’ll do it in the subset)
    full_dataset = ImageFolder(root=data_dir, transform=None, is_valid_file=is_image_valid)
    # Persist current class mapping
    with open(class_index_path, "w") as f:
        json.dump(full_dataset.class_to_idx, f)

    # Split
    indices = list(range(len(full_dataset)))
    random.shuffle(indices)
    split = int((1 - val_split) * len(full_dataset))
    train_idx, val_idx = indices[:split], indices[split:]

    # Transforms
    norm_mean, norm_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    # Datasets/Loaders
    pin_mem = device.type == "cuda"
    persistent = num_workers > 0  # only valid when workers>0
    train_set = SubsetWithTransform(full_dataset, train_idx, transform=train_transform)
    val_set   = SubsetWithTransform(full_dataset, val_idx,   transform=val_transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persistent)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin_mem, persistent_workers=persistent)

    # Model
    weights = ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Optional warm-up: freeze backbone for 1–2 epochs
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = True  # set False to freeze if you want a 1–2 epoch warmup

    model = model.to(device)

    # Load previous weights if present (ignore if shapes mismatch)
    if os.path.exists(model_path):
        try:
            state = torch.load(model_path, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"🔄 Loaded existing weights from {model_path}")
        except Exception as e:
            print(f"⚠️ Could not load {model_path}: {e}")

    # Train setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    best_val_acc = 0.0
    best_w = copy.deepcopy(model.state_dict())
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        ep0 = time.time()

        # ---- Train ----
        model.train()
        tr_loss, tr_correct = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            tr_correct += (logits.argmax(1) == y).sum().item()

        tr_loss /= len(train_set)
        tr_acc = 100.0 * tr_correct / len(train_set)

        # ---- Validate ----
        model.eval()
        va_loss, va_correct = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                va_loss += loss.item() * x.size(0)
                va_correct += (logits.argmax(1) == y).sum().item()

        va_loss /= len(val_set)
        va_acc = 100.0 * va_correct / len(val_set)

        scheduler.step()
        dt = time.time() - ep0

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_w = copy.deepcopy(model.state_dict())

        print(f"✅ Epoch {epoch}/{epochs}: "
              f"Train Loss {tr_loss:.4f}, Train Acc {tr_acc:.2f}% | "
              f"Val Loss {va_loss:.4f}, Val Acc {va_acc:.2f}% | "
              f"⏱️ {dt:.2f}s")

    # Save best
    model.load_state_dict(best_w)
    try:
        torch.save(model.state_dict(), fine_tuned_model_path)
        print(f"✅ Saved best to '{fine_tuned_model_path}' (Val Acc: {best_val_acc:.2f}%)")
    except Exception as e:
        print(f"❌ Save failed: {e}")

    print(f"⏱️ Total: {(time.time()-t0)/60:.2f} min")

if __name__ == "__main__":
    # Windows-safe entry point; prevents re-import side effects in DataLoader workers
    # torch.multiprocessing.set_start_method("spawn", force=True)  # optional
    main()
