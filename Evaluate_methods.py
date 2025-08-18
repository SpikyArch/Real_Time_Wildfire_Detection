# evaluate_methods.py
import os
import cv2
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# ---- Your folders ----
fire_imgs_folder = r"U:\Dissertation\Data\FLAME\Images"
gt_masks_folder  = r"U:\Dissertation\Data\FLAME\Masks"
frame_step = 10

# ---- Import your pipelines (requires tiny helper functions added) ----
# Expecting:
#   from Colour_Thresholding import color_mask_from_bgr
#   from main import wavelet_mask_from_bgr
from Colour_Thresholding import color_mask_from_bgr   # <-- needs your ok to add
# maskA = color_mask_from_bgr(frame_bgr)
from main import wavelet_mask_from_bgr                # <-- needs your ok to add

def load_gt_mask(stem):
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        p = os.path.join(gt_masks_folder, stem + ext)
        if os.path.isfile(p):
            gt = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                return gt
    return None

def iou_score(gt_bool, pr_bool):
    tp = np.logical_and(gt_bool, pr_bool).sum()
    fp = np.logical_and(~gt_bool, pr_bool).sum()
    fn = np.logical_and(gt_bool, ~pr_bool).sum()
    denom = tp + fp + fn
    return (tp / denom) if denom else 0.0

def eval_mask_lists(all_gt, all_pr):
    gt = np.concatenate(all_gt).astype(np.uint8)
    pr = np.concatenate(all_pr).astype(np.uint8)
    acc = accuracy_score(gt, pr)
    pre = precision_score(gt, pr, zero_division=0)
    rec = recall_score(gt, pr, zero_division=0)
    f1  = f1_score(gt, pr, zero_division=0)
    iou = iou_score(gt.astype(bool), pr.astype(bool))
    return acc, pre, rec, f1, iou

# Collectors
all_gt_A, all_pr_A = [], []
all_gt_B, all_pr_B = [], []
all_gt_F, all_pr_F = [], []     # fused (optional)

# Iterate images
image_files = sorted([f for f in os.listdir(fire_imgs_folder)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))])

for idx, image_file in enumerate(image_files):
    if idx % frame_step != 0:
        continue

    img_path = os.path.join(fire_imgs_folder, image_file)
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"[skip] cannot read {img_path}")
        continue

    # Resize to match your pipelines (640x512 in main.py)
    frame = cv2.resize(frame, (640, 512), interpolation=cv2.INTER_AREA)

    # Ground truth
    stem = os.path.splitext(image_file)[0]
    gt = load_gt_mask(stem)
    if gt is None:
        print(f"[metrics] No GT for {image_file}")
        continue
    gt = cv2.resize(gt, (640, 512), interpolation=cv2.INTER_NEAREST)
    gt_bool = (gt > 0)

    # ---- Method A: Colour ----
    mask_A = color_mask_from_bgr(frame)   # expects uint8 {0,255}
    prA_bool = (mask_A > 0)

    # ---- Method B: Wavelet ----
    mask_B = wavelet_mask_from_bgr(frame) # expects uint8 {0,255}
    prB_bool = (mask_B > 0)

    # ---- Optional Fusion (soft consensus OR) ----
    pa = cv2.blur(prA_bool.astype(np.float32), (7,7))
    pb = cv2.blur(prB_bool.astype(np.float32), (7,7))
    consensus = 0.5*pa + 0.5*pb
    fused_bool = (consensus >= 0.40) | ( (pa>=0.75) | (pb>=0.75) )

    # Collect flattened
    all_gt_A.append(gt_bool.flatten().astype(np.uint8))
    all_pr_A.append(prA_bool.flatten().astype(np.uint8))
    all_gt_B.append(gt_bool.flatten().astype(np.uint8))
    all_pr_B.append(prB_bool.flatten().astype(np.uint8))
    all_gt_F.append(gt_bool.flatten().astype(np.uint8))
    all_pr_F.append(fused_bool.flatten().astype(np.uint8))

# ---- Overall metrics ----
def report(tag, acc, pre, rec, f1, iou):
    print(f"\n=== {tag} ===")
    print(f"Accuracy={acc:.4f}  Precision={pre:.4f}  Recall={rec:.4f}  F1={f1:.4f}  IoU={iou:.4f}")

if all_gt_A:
    report("Method A (Colour)", *eval_mask_lists(all_gt_A, all_pr_A))
else:
    print("\nNo samples evaluated for Method A.")

if all_gt_B:
    report("Method B (Wavelet)", *eval_mask_lists(all_gt_B, all_pr_B))
else:
    print("\nNo samples evaluated for Method B.")

if all_gt_F:
    report("Fusion (A+B)", *eval_mask_lists(all_gt_F, all_pr_F))
else:
    print("\nNo samples evaluated for Fusion.")
