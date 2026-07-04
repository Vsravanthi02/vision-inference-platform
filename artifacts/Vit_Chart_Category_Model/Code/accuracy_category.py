import json
import torch
from PIL import Image
from torchvision import transforms
import timm
import numpy as np
import os
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ========== CONFIG ==========
MODEL_PATH = r"D:\Vision_mlflow\models\chart_category_vit_model.pt"
OUTPUT_DIR = r"D:\Vision_mlflow\outputs"

# Test configuration
IMG_SIZE = 288
MODEL_NAME = 'vit_base_patch16_224'
USE_TTA = True
TTA_MAX_OPS = 4
TTA_SEQUENTIAL = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

# ========== LOAD MODEL & MAPPINGS ==========
print("=" * 70)
print("CATEGORY CHART CLASSIFIER - ACCURACY CHECKER")
print("=" * 70)

# Load checkpoint
print(f"\n🤖 Loading model from: {MODEL_PATH}")
try:
    ckpt = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

    
    # Extract mappings
    category_to_idx = ckpt.get("category_to_idx", {})
    chart_to_category = ckpt.get("chart_to_category", {})
    config = ckpt.get("config", {})
    
    idx_to_category = {v: k for k, v in category_to_idx.items()}
    num_classes = len(category_to_idx)
    
    print(f"✅ Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    print(f"   Best validation accuracy: {ckpt.get('metrics', {}).get('best_val_acc', 0):.2f}%")
    print(f"   EMA enabled: {ckpt.get('ema', False)}")
    print(f"\n📦 Categories ({num_classes}):")
    for idx, cat in sorted(idx_to_category.items()):
        print(f"   [{idx}] {cat}")
    
except Exception as e:
    print(f"❌ Error loading checkpoint: {e}")
    exit(1)

# Create model
try:
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=num_classes,
        img_size=IMG_SIZE,
        drop_rate=0.1,
        drop_path_rate=0.1,
    )
    
    # Load weights (prefer EMA weights if available)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().to(device)
    
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n✅ Model loaded: {params_m:.2f}M parameters")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# ========== IMAGE TRANSFORMS ==========
base_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225]),
])

# ========== TTA ==========
@torch.no_grad()
def tta_predict(model, x, max_ops=4, sequential=False):
    """Test-Time Augmentation"""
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

# ========== PREDICTION FUNCTIONS ==========
@torch.no_grad()
def predict_category(image: Image.Image, top_k=3, use_tta=USE_TTA):
    """
    Predict chart category
    
    Returns:
        predictions: List of (category, confidence) tuples
    """
    x = base_transform(image.convert("RGB")).unsqueeze(0).to(device)
    
    if use_tta:
        logits = tta_predict(model, x, TTA_MAX_OPS, TTA_SEQUENTIAL)
    else:
        logits = model(x)
    
    probs = torch.softmax(logits, dim=1)[0].cpu()
    top_probs, top_indices = torch.topk(probs, min(top_k, num_classes))
    
    predictions = []
    for prob, idx in zip(top_probs, top_indices):
        category = idx_to_category[int(idx)]
        confidence = float(prob)
        predictions.append((category, confidence))
    
    return predictions

# ========== SINGLE IMAGE TEST ==========
def test_single_image(image_path, chart_type=None, show_top_k=5):
    """Test a single image and show predictions"""
    try:
        img = Image.open(image_path).convert("RGB")
        print(f"\n📊 Testing: {os.path.basename(image_path)}")
        print(f"   Size: {img.size}")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None
    
    # Get ground truth
    ground_truth = None
    if chart_type and chart_type in chart_to_category:
        ground_truth = chart_to_category[chart_type]
        print(f"   Chart type: {chart_type}")
        print(f"   Ground truth: {ground_truth}")
    
    # Predict
    t0 = time.perf_counter()
    predictions = predict_category(img, top_k=show_top_k, use_tta=USE_TTA)
    t1 = time.perf_counter()
    
    print(f"\n🔬 Predictions (inference: {(t1-t0)*1000:.1f}ms):")
    for i, (category, conf) in enumerate(predictions, 1):
        bar = "█" * int(conf * 20)
        marker = "✓" if category == ground_truth else " "
        print(f"   {marker} {i}. {category:<40} {conf:.4f} ({conf*100:.2f}%) {bar}")
    
    top_category, top_conf = predictions[0]
    is_correct = (top_category == ground_truth) if ground_truth else None
    
    if is_correct is not None:
        if is_correct:
            print(f"\n✅ CORRECT! Predicted: {top_category}")
        else:
            print(f"\n❌ INCORRECT! Predicted: {top_category}, Expected: {ground_truth}")
    
    # Confidence level
    if top_conf > 0.95:
        level = "🟢 Very High"
    elif top_conf > 0.85:
        level = "🟡 High"
    elif top_conf > 0.70:
        level = "🟠 Moderate"
    else:
        level = "🔴 Low"
    print(f"   Confidence: {level} ({top_conf:.2%})")
    
    return {
        'prediction': top_category,
        'confidence': top_conf,
        'is_correct': is_correct,
        'ground_truth': ground_truth,
        'all_predictions': predictions
    }

# ========== FOLDER TEST ==========
def test_folder(folder_path, chart_type=None, max_images=None, use_tta=False):
    """Test all images in a folder"""
    image_files = [f for f in os.listdir(folder_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
    
    if max_images:
        image_files = image_files[:max_images]
    
    print(f"\n📁 Testing folder: {os.path.basename(folder_path)}")
    print(f"   Images: {len(image_files)}")
    if chart_type:
        print(f"   Chart type: {chart_type}")
        ground_truth = chart_to_category.get(chart_type)
        print(f"   Ground truth: {ground_truth}")
    
    results = []
    correct = 0
    total = 0
    
    t0 = time.perf_counter()
    for i, img_file in enumerate(image_files, 1):
        img_path = os.path.join(folder_path, img_file)
        
        try:
            img = Image.open(img_path).convert("RGB")
            predictions = predict_category(img, top_k=1, use_tta=use_tta)
            pred_category, conf = predictions[0]
            
            is_correct = None
            if chart_type and chart_type in chart_to_category:
                ground_truth = chart_to_category[chart_type]
                is_correct = (pred_category == ground_truth)
                if is_correct:
                    correct += 1
                total += 1
            
            results.append({
                'image': img_file,
                'prediction': pred_category,
                'confidence': conf,
                'is_correct': is_correct,
                'ground_truth': ground_truth if chart_type else None
            })
            
            if i % 10 == 0 or i == len(image_files):
                acc_str = f" | Acc: {100*correct/total:.1f}%" if total > 0 else ""
                print(f"   [{i}/{len(image_files)}]{acc_str}")
                
        except Exception as e:
            print(f"   ❌ Error: {img_file}: {e}")
    
    t1 = time.perf_counter()
    
    if total > 0:
        accuracy = 100 * correct / total
        print(f"\n📊 Results:")
        print(f"   Total: {total}")
        print(f"   Correct: {correct}")
        print(f"   Accuracy: {accuracy:.2f}%")
        print(f"   Time: {fmt_time(t1-t0)} ({(t1-t0)/len(image_files)*1000:.1f}ms/image)")
    
    return results

# ========== FULL DATASET TEST ==========
def test_full_dataset(dataset_root, max_per_folder=None, use_tta=False):
    """Test entire dataset"""
    print("\n" + "=" * 70)
    print("FULL DATASET EVALUATION")
    print("=" * 70)
    
    all_results = []
    category_results = defaultdict(lambda: {'correct': 0, 'total': 0})
    chart_type_results = {}
    
    all_true_labels = []
    all_pred_labels = []
    
    chart_folders = [f for f in os.listdir(dataset_root) 
                     if os.path.isdir(os.path.join(dataset_root, f))]
    
    print(f"\n📁 Found {len(chart_folders)} chart type folders")
    
    total_start = time.perf_counter()
    
    for folder_idx, chart_type in enumerate(sorted(chart_folders), 1):
        folder_path = os.path.join(dataset_root, chart_type)
        
        if chart_type not in chart_to_category:
            print(f"\n⚠️  [{folder_idx}/{len(chart_folders)}] Skipping {chart_type} (no mapping)")
            continue
        
        ground_truth_category = chart_to_category[chart_type]
        print(f"\n[{folder_idx}/{len(chart_folders)}] {chart_type} → {ground_truth_category}")
        
        folder_results = test_folder(folder_path, chart_type, max_per_folder, use_tta)
        
        correct = sum(1 for r in folder_results if r['is_correct'])
        total = len(folder_results)
        
        if total > 0:
            accuracy = 100 * correct / total
            chart_type_results[chart_type] = {
                'accuracy': accuracy,
                'correct': correct,
                'total': total,
                'category': ground_truth_category
            }
            
            category_results[ground_truth_category]['correct'] += correct
            category_results[ground_truth_category]['total'] += total
            
            for r in folder_results:
                if r['is_correct'] is not None:
                    all_true_labels.append(category_to_idx[r['ground_truth']])
                    all_pred_labels.append(category_to_idx[r['prediction']])
            
            all_results.extend(folder_results)
    
    total_end = time.perf_counter()
    
    # ========== OVERALL STATS ==========
    print("\n" + "=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)
    
    total_correct = sum(1 for r in all_results if r['is_correct'])
    total_tested = len(all_results)
    overall_accuracy = 100 * total_correct / total_tested if total_tested > 0 else 0
    
    print(f"\n📊 Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"   Total images: {total_tested}")
    print(f"   Correct: {total_correct}")
    print(f"   Incorrect: {total_tested - total_correct}")
    print(f"   Total time: {fmt_time(total_end - total_start)}")
    print(f"   Avg time/image: {(total_end-total_start)/total_tested*1000:.1f}ms")
    
    # Confidence stats
    avg_confidence = np.mean([r['confidence'] for r in all_results])
    avg_conf_correct = np.mean([r['confidence'] for r in all_results if r['is_correct']])
    avg_conf_incorrect = np.mean([r['confidence'] for r in all_results if not r['is_correct']]) \
                         if total_correct < total_tested else 0
    
    print(f"\n📈 Confidence Statistics:")
    print(f"   Average: {avg_confidence:.2%}")
    print(f"   Correct: {avg_conf_correct:.2%}")
    if total_correct < total_tested:
        print(f"   Incorrect: {avg_conf_incorrect:.2%}")
    
    # ========== PER-CATEGORY ==========
    print("\n" + "=" * 70)
    print("PER-CATEGORY ACCURACY")
    print("=" * 70)
    
    for category in sorted(category_results.keys()):
        stats = category_results[category]
        acc = 100 * stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        print(f"\n{category}:")
        print(f"   Accuracy: {acc:.2f}%")
        print(f"   Correct: {stats['correct']}/{stats['total']}")
    
    # ========== TOP/WORST CHART TYPES ==========
    print("\n" + "=" * 70)
    print("CHART TYPE PERFORMANCE")
    print("=" * 70)
    
    sorted_chart_types = sorted(chart_type_results.items(), 
                                key=lambda x: x[1]['accuracy'], 
                                reverse=True)
    
    print("\n🏆 Top 10 Best:")
    for i, (chart, stats) in enumerate(sorted_chart_types[:10], 1):
        print(f"   {i:2d}. {chart:<30} {stats['accuracy']:6.2f}% ({stats['correct']}/{stats['total']})")
    
    print("\n⚠️  Top 10 Worst:")
    for i, (chart, stats) in enumerate(sorted_chart_types[-10:][::-1], 1):
        print(f"   {i:2d}. {chart:<30} {stats['accuracy']:6.2f}% ({stats['correct']}/{stats['total']})")
    
    # ========== CONFUSION MATRIX ==========
    if len(all_true_labels) > 0:
        print("\n" + "=" * 70)
        print("CONFUSION MATRIX")
        print("=" * 70)
        
        cm = confusion_matrix(all_true_labels, all_pred_labels)
        
        # Text matrix
        print("\n(Rows: True, Columns: Predicted)")
        header = "True\\Pred |"
        for idx in range(num_classes):
            header += f" {idx:3d} |"
        print(header)
        print("-" * len(header))
        
        for true_idx in range(num_classes):
            row = f"    {true_idx:3d}   |"
            for pred_idx in range(num_classes):
                row += f" {cm[true_idx][pred_idx]:3d} |"
            row += f"  {idx_to_category[true_idx]}"
            print(row)
        
        # Classification report
        print("\n" + "=" * 70)
        print("CLASSIFICATION REPORT")
        print("=" * 70)
        target_names = [idx_to_category[i] for i in range(num_classes)]
        report = classification_report(all_true_labels, all_pred_labels, 
                                      target_names=target_names, 
                                      digits=4, zero_division=0)
        print(report)
        
        # Save confusion matrix plot
        plot_confusion_matrix(cm, save_path=os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    
    # Save results
    results_dict = {
        'overall_accuracy': overall_accuracy,
        'total_tested': total_tested,
        'total_correct': total_correct,
        'category_results': dict(category_results),
        'chart_type_results': chart_type_results,
        'avg_confidence': avg_confidence
    }
    
    results_path = os.path.join(OUTPUT_DIR, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2)
    print(f"\n💾 Results saved: {results_path}")
    
    return results_dict

# ========== VISUALIZATION ==========
def plot_confusion_matrix(cm, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(12, 10))
    
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=[idx_to_category[i] for i in range(num_classes)],
                yticklabels=[idx_to_category[i] for i in range(num_classes)],
                cbar_kws={'label': 'Accuracy'})
    
    plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    plt.ylabel('True Category', fontsize=12)
    plt.xlabel('Predicted Category', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"💾 Confusion matrix saved: {save_path}")
    plt.close()

# ========== MAIN ==========
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("TEST MODES")
    print("=" * 70)
    print("Uncomment the example you want to run:\n")
    
    # Example 1: Single image
    print("📌 Example 1: Single Image")
    test_image = r"D:\Vision_mlflow\Charts\Charts\Pie\pie_chart_3.png"
    result = test_single_image(test_image, chart_type="bar-chart", show_top_k=5)
    
    # Example 2: Single folder
    print("\n📌 Example 2: Folder Test")
    # folder = r"D:\Tablue\Model_Training\Images\charts_selected\bar-chart"
    # results = test_folder(folder, chart_type="bar-chart", max_images=50, use_tta=False)
    
    # Example 3: Full dataset
    #print("\n📌 Example 3: Full Dataset Evaluation")
    #dataset_root = r"/home/roger/internship/gather-tableau/D:\Tablue\Web_Scrapping\Tablaue\results\downloads/charts"
    #results = test_full_dataset(dataset_root, max_per_folder=100, use_tta=False)
    
    print("\n" + "=" * 70)
    print("Ready to test! Uncomment examples above to run.")
    print("=" * 70)