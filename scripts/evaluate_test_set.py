import sys
import random
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from tqdm import tqdm

try:
    import torchxrayvision as xrv
except ImportError:
    print("Please install torchxrayvision: uv add torchxrayvision")
    sys.exit(1)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_DIR = PROJECT_ROOT / "data" / "processed" / "wrist" / "images" / "test"
TEST_LBL_DIR = PROJECT_ROOT / "data" / "processed" / "wrist" / "labels" / "test"
WEIGHT_PATH  = PROJECT_ROOT / "model_registry" / "wrist" / "pediatric" / "classifier_densenet121_v1.pt"

# DenseNet Wrapper
class XRayDenseNet121(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(1024, 2))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features2(x)
        return self.head(features)

def extract_crop(image, cx_norm, cy_norm, w_norm, h_norm, padding=0.20):
    img_h, img_w = image.shape[:2]
    cx = cx_norm * img_w
    cy = cy_norm * img_h
    bw = w_norm * img_w
    bh = h_norm * img_h
    pad_x, pad_y = bw * padding, bh * padding
    x1 = max(0, int(cx - bw / 2 - pad_x))
    y1 = max(0, int(cy - bh / 2 - pad_y))
    x2 = min(img_w, int(cx + bw / 2 + pad_x))
    y2 = min(img_h, int(cy + bh / 2 + pad_y))
    if x2 <= x1 or y2 <= y1: return None
    return image[y1:y2, x1:x2]

def random_normal_crop(image, min_size=32):
    img_h, img_w = image.shape[:2]
    if img_h < min_size * 2 or img_w < min_size * 2: return None
    crop_w, crop_h = random.randint(img_w//5, img_w//2), random.randint(img_h//5, img_h//2)
    margin_x, margin_y = img_w//5, img_h//5
    max_x, max_y = img_w - crop_w - margin_x, img_h - crop_h - margin_y
    if max_x <= margin_x or max_y <= margin_y: return None
    
    x1 = random.randint(margin_x, max_x)
    y1 = random.randint(margin_y, max_y)
    return image[y1:y1+crop_h, x1:x1+crop_w]

def main():
    if not TEST_LBL_DIR.exists():
        print(f"Test labels missing at {TEST_LBL_DIR}")
        return

    lbl_files = list(TEST_LBL_DIR.glob("*.txt"))
    positive_files = [f for f in lbl_files if f.stat().st_size > 0]
    negative_files = [f for f in lbl_files if f.stat().st_size == 0]

    fracture_crops = []
    normal_crops = []

    print("\n1. EXTRACTING TEST CROPS IN-MEMORY")
    print("-" * 55)
    for lbl in tqdm(positive_files, desc="Fracture"):
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            if (TEST_IMG_DIR / (lbl.stem + ext)).exists():
                img_path = TEST_IMG_DIR / (lbl.stem + ext)
                break
        if not img_path: continue
        
        img = cv2.imread(str(img_path))
        with open(lbl, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    c = extract_crop(img, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                    if c is not None and c.shape[0] >= 32 and c.shape[1] >= 32:
                        fracture_crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))
    
    target_normal = len(fracture_crops)
    random.seed(42)
    random.shuffle(negative_files)
    
    for lbl in tqdm(negative_files, desc="Normal  "):
        if len(normal_crops) >= target_normal: break
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            if (TEST_IMG_DIR / (lbl.stem + ext)).exists():
                img_path = TEST_IMG_DIR / (lbl.stem + ext)
                break
        if not img_path: continue
        
        img = cv2.imread(str(img_path))
        for _ in range(3):
            if len(normal_crops) >= target_normal: break
            c = random_normal_crop(img)
            if c is not None and c.shape[0] >= 32 and c.shape[1] >= 32:
                normal_crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))

    print(f"\nConstructed balanced test set: {len(fracture_crops)} Fracture, {len(normal_crops)} Normal")

    print("\n2. RUNNING DENSENET CLASSIFIER")
    print("-" * 55)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    backbone = xrv.models.DenseNet(weights="densenet121-res224-all")
    model = XRayDenseNet121(backbone)
    ckpt = torch.load(str(WEIGHT_PATH), map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
        transforms.Lambda(lambda x: x * 1024),
    ])

    all_crops = [(c, 1) for c in fracture_crops] + [(c, 0) for c in normal_crops]
    
    all_preds, all_labels, all_probs = [], [], []
    batch_size = 64
    
    with torch.no_grad():
        for i in tqdm(range(0, len(all_crops), batch_size), desc="Evaluating"):
            batch = all_crops[i:i+batch_size]
            tensors, labels = [], []
            for crop_img, lbl in batch:
                pil_img = Image.fromarray(crop_img)
                tensors.append(transform(pil_img).unsqueeze(0))
                labels.append(lbl)
            
            x = torch.cat(tensors).to(device)
            with torch.cuda.amp.autocast(enabled=True):
                logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels)
            
    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    
    print("\n" + "="*55)
    print("TRUE TEST METRICS (NO LEAKAGE)")
    print("="*55)
    print(f"Test Accuracy : {acc:.4f}")
    print(f"Test AUC      : {auc:.4f}")
    print("\n" + classification_report(all_labels, all_preds, target_names=["normal", "fracture"], digits=3))

if __name__ == "__main__":
    main()
