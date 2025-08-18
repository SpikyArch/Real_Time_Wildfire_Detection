# import cv2
# import numpy as np
# import os

# # ---- Config (match main.py style) ----
# frame_step = 10
# fire_imgs_folder = r"U:\Dissertation\Data\FLAME\Images"

# # === Metrics config (ADD) ===
# gt_masks_folder = r"U:\Dissertation\Data\FLAME\Masks"  # <-- adjust if needed
# valid_mask_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# # Accumulators
# TP_total = 0
# FP_total = 0
# FN_total = 0
# TN_total = 0
# num_eval = 0

# def find_gt_mask_path(stem):
#     """Try common extensions for a matching ground-truth mask file."""
#     for ext in valid_mask_exts:
#         candidate = os.path.join(gt_masks_folder, stem + ext)
#         if os.path.isfile(candidate):
#             return candidate
#     return None

# def compute_metrics(pred_mask_bool, gt_mask_bool):
#     """Return TP, FP, FN, TN and derived metrics."""
#     TP = int(np.logical_and(pred_mask_bool,  gt_mask_bool).sum())
#     FP = int(np.logical_and(pred_mask_bool, ~gt_mask_bool).sum())
#     FN = int(np.logical_and(~pred_mask_bool,  gt_mask_bool).sum())
#     TN = int(np.logical_and(~pred_mask_bool, ~gt_mask_bool).sum())

#     denom_p = TP + FP
#     denom_r = TP + FN
#     denom_i = TP + FP + FN
#     total    = TP + FP + FN + TN

#     precision = TP / denom_p if denom_p else 0.0
#     recall    = TP / denom_r if denom_r else 0.0
#     f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
#     iou       = TP / denom_i if denom_i else 0.0
#     accuracy  = (TP + TN) / total if total else 0.0

#     return TP, FP, FN, TN, precision, recall, f1, iou, accuracy

# # HSV thresholds for fire-like colours (red→yellow, high S & V)

# # lower_fire = np.array([0, 75, 75], dtype=np.uint8)
# # upper_fire = np.array([50, 255, 255], dtype=np.uint8)

# # lower red/orange/yellow
# lower1 = np.array([0, 75, 75])
# upper1 = np.array([50, 255, 255])

# # upper deep red wraparound
# lower2 = np.array([160, 75, 75])
# upper2 = np.array([179, 255, 255])


# # Morphology
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
# open_iters   = 2
# dilate_iters = 1

# # Get all image files (like main.py)
# image_files = sorted([
#     f for f in os.listdir(fire_imgs_folder)
#     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))
# ])

# for frame_count, image_file in enumerate(image_files):
#     if frame_count % frame_step != 0:
#         continue

#     img_path = os.path.join(fire_imgs_folder, image_file)
#     frame = cv2.imread(img_path)
#     if frame is None:
#         print(f"Could not read {img_path}")
#         continue

#     # Resize to (640, 512) like main.py
#     frame = cv2.resize(frame, (640, 512))
#     original_frame = frame.copy()

#     # --- Colour thresholding in HSV ---
#     hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
#     mask1 = cv2.inRange(hsv, lower1, upper1)
#     mask2 = cv2.inRange(hsv, lower2, upper2)
#     mask  = cv2.bitwise_or(mask1, mask2)

#     # --- Erosion/Dilation (opening) to clean small blobs ---
#     mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iters)
#     mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=dilate_iters)

#     # === Metrics (now INSIDE the loop) ===
#     stem = os.path.splitext(image_file)[0]
#     gt_path = find_gt_mask_path(stem)

#     if gt_path is not None:
#         gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
#         if gt is None:
#             print(f"[metrics] Could not read GT: {gt_path}")
#         else:
#             gt = cv2.resize(gt, (640, 512), interpolation=cv2.INTER_NEAREST)

#             gt_bool   = gt > 0
#             pred_bool = mask > 0

#             TP, FP, FN, TN, P, R, F1, IoU, Acc = compute_metrics(pred_bool, gt_bool)

#             TP_total += TP
#             FP_total += FP
#             FN_total += FN
#             TN_total += TN
#             num_eval += 1

#             print(f"[metrics] {image_file}  P={P:.3f}  R={R:.3f}  F1={F1:.3f}  IoU={IoU:.3f}  Acc={Acc:.3f}")
#     else:
#         print(f"[metrics] No GT mask found for: {image_file} (looked in {gt_masks_folder})")

#     # --- Build overlay + show (

#     # end of for loop   
#     cv2.destroyAllWindows()

# # === Overall metrics (ADD AT END, OUTSIDE LOOP) ===
# if num_eval > 0:
#     denom_p = TP_total + FP_total
#     denom_r = TP_total + FN_total
#     denom_i = TP_total + FP_total + FN_total
#     total   = TP_total + FP_total + FN_total + TN_total

#     P  = TP_total / denom_p if denom_p else 0.0
#     R  = TP_total / denom_r if denom_r else 0.0
#     F1 = (2 * P * R / (P + R)) if (P + R) else 0.0
#     IoU = TP_total / denom_i if denom_i else 0.0
#     Acc = (TP_total + TN_total) / total if total else 0.0

#     print("\n=== OVERALL (micro-averaged) ===")
#     print(f"Images evaluated: {num_eval}")
#     print(f"TP={TP_total}  FP={FP_total}  FN={FN_total}  TN={TN_total}")
#     print(f"Precision={P:.4f}  Recall={R:.4f}  F1={F1:.4f}  IoU={IoU:.4f}  Accuracy={Acc:.4f}")
# else:
#     print("\n=== OVERALL === No ground-truth masks evaluated.")

import cv2
import numpy as np
import os

# ---- Config (match main.py style) ----
frame_step = 10
fire_imgs_folder = r"U:\Dissertation\Data\FLAME\Images"

# === Metrics config (ADD) ===
gt_masks_folder = r"U:\Dissertation\Data\FLAME\Masks"  # <-- adjust if needed
valid_mask_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# Accumulators
TP_total = 0
FP_total = 0
FN_total = 0
TN_total = 0
num_eval = 0

def find_gt_mask_path(stem):
    """Try common extensions for a matching ground-truth mask file."""
    for ext in valid_mask_exts:
        candidate = os.path.join(gt_masks_folder, stem + ext)
        if os.path.isfile(candidate):
            return candidate
    return None

def compute_metrics(pred_mask_bool, gt_mask_bool):
    """Return TP, FP, FN, TN and derived metrics."""
    TP = int(np.logical_and(pred_mask_bool,  gt_mask_bool).sum())
    FP = int(np.logical_and(pred_mask_bool, ~gt_mask_bool).sum())
    FN = int(np.logical_and(~pred_mask_bool,  gt_mask_bool).sum())
    TN = int(np.logical_and(~pred_mask_bool, ~gt_mask_bool).sum())

    denom_p = TP + FP
    denom_r = TP + FN
    denom_i = TP + FP + FN
    total    = TP + FP + FN + TN

    precision = TP / denom_p if denom_p else 0.0
    recall    = TP / denom_r if denom_r else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    iou       = TP / denom_i if denom_i else 0.0
    accuracy  = (TP + TN) / total if total else 0.0

    return TP, FP, FN, TN, precision, recall, f1, iou, accuracy

# HSV thresholds for fire-like colours (red→yellow, high S & V)

# lower_fire = np.array([0, 75, 75], dtype=np.uint8)
# upper_fire = np.array([50, 255, 255], dtype=np.uint8)

# lower red/orange/yellow
lower1 = np.array([0, 75, 75])
upper1 = np.array([50, 255, 255])

# upper deep red wraparound
lower2 = np.array([160, 75, 75])
upper2 = np.array([179, 255, 255])

# Morphology
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
open_iters   = 2
dilate_iters = 1

# >>> ADDED: reusable function so other scripts can call your colour mask
def color_mask_from_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Build a binary fire mask from a BGR frame using your HSV thresholds
    (two red ranges) + morphology. Returns uint8 mask {0,255}, same size as input.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask  = cv2.bitwise_or(mask1, mask2)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=open_iters)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=dilate_iters)
    return mask
# <<< ADDED

# Get all image files (like main.py)
image_files = sorted([
    f for f in os.listdir(fire_imgs_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'))
])

# >>> ADDED: guard so importing this file doesn’t auto-run the loop
if __name__ == "__main__":
    for frame_count, image_file in enumerate(image_files):
        if frame_count % frame_step != 0:
            continue

        img_path = os.path.join(fire_imgs_folder, image_file)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Could not read {img_path}")
            continue

        # Resize to (640, 512) like main.py
        frame = cv2.resize(frame, (640, 512))
        original_frame = frame.copy()

        # --- Colour thresholding in HSV (use the function so behaviour stays identical) ---
        mask = color_mask_from_bgr(frame)

        # === Metrics (now INSIDE the loop) ===
        stem = os.path.splitext(image_file)[0]
        gt_path = find_gt_mask_path(stem)

        if gt_path is not None:
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if gt is None:
                print(f"[metrics] Could not read GT: {gt_path}")
            else:
                gt = cv2.resize(gt, (640, 512), interpolation=cv2.INTER_NEAREST)

                gt_bool   = gt > 0
                pred_bool = mask > 0

                TP, FP, FN, TN, P, R, F1, IoU, Acc = compute_metrics(pred_bool, gt_bool)

                TP_total += TP
                FP_total += FP
                FN_total += FN
                TN_total += TN
                num_eval += 1

                print(f"[metrics] {image_file}  P={P:.3f}  R={R:.3f}  F1={F1:.3f}  IoU={IoU:.3f}  Acc={Acc:.3f}")
        else:
            print(f"[metrics] No GT mask found for: {image_file} (looked in {gt_masks_folder})")

        # (optional visualisation if you want)
        # colored = np.zeros_like(frame); colored[mask > 0] = [0, 255, 0]
        # overlay = cv2.addWeighted(original_frame, 0.5, colored, 0.5, 0)
        # cv2.imshow("Detections (Colour)", overlay)
        # cv2.imshow("Original", original_frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    # <<< end for loop

    # make sure windows close *after* the loop (not inside it)
    cv2.destroyAllWindows()

    # === Overall metrics (ADD AT END, OUTSIDE LOOP) ===
    if num_eval > 0:
        denom_p = TP_total + FP_total
        denom_r = TP_total + FN_total
        denom_i = TP_total + FP_total + FN_total
        total   = TP_total + FP_total + FN_total + TN_total

        P  = TP_total / denom_p if denom_p else 0.0
        R  = TP_total / denom_r if denom_r else 0.0
        F1 = (2 * P * R / (P + R)) if (P + R) else 0.0
        IoU = TP_total / denom_i if denom_i else 0.0
        Acc = (TP_total + TN_total) / total if total else 0.0

        print("\n=== OVERALL (micro-averaged) ===")
        print(f"Images evaluated: {num_eval}")
        print(f"TP={TP_total}  FP={FP_total}  FN={FN_total}  TN={TN_total}")
        print(f"Precision={P:.4f}  Recall={R:.4f}  F1={F1:.4f}  IoU={IoU:.4f}  Accuracy={Acc:.4f}")
    else:
        print("\n=== OVERALL === No ground-truth masks evaluated.")
