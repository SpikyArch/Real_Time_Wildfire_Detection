# import cv2
# import numpy as np
# import os
# from ImProc_Detect_funcs import ImageProcessor
# from datetime import date
# from sklearn.cluster import DBSCAN
# from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score


# # Config
# frame_step = 10
# fire_imgs_folder = r"U:\Dissertation\Data\FLAME\Images"
# ground_truths = r"U:\Dissertation\Data\FLAME\Masks" 
# # U:\Dissertation\Data\FLAME\Images - FLAME dataset (segmentation images)
# # U:\Dissertation\Data\FLAME\Masks - FLAME dataset (segmentation masks)
# # U:\Dissertation\Data\yolov8_augmentation\train\images - Aditya fire images AUGMENTATED
# # U:\Dissertation\Data\yolov8_non_augmentation\train\images - Aditya fire images NO augmentation
# # U:\Dissertation\Data\Binary\Binary\Unimodal\thermal_modality\train\Fire - THERMAL UNIMODAL
# # U:\Dissertation\Data\Binary\Binary\Unimodal\rgb_modality\train\Fire     - RGB UNIMODAL
# detection_folder = r"U:\Dissertation\Data\Detection & Segmentation output\Detected"
# original_imgs_folder = r"U:\Dissertation\Data\Detection & Segmentation output\Original"
# os.makedirs(detection_folder, exist_ok=True)
# os.makedirs(original_imgs_folder, exist_ok=True)

# all_gt = []
# all_pred = []


# # Detection parameters
# alpha = 0.5
# beta = 20
# R_thresh = 70
# B_thresh = 200
# contour_area = 450

# # Get all image files
# image_files = sorted([
#     f for f in os.listdir(fire_imgs_folder)
#     if f.lower().endswith(('.png', '.jpg', '.jpeg'))
# ])

# # Process each image
# for frame_count, image_file in enumerate(image_files):
#     if frame_count % frame_step != 0:
#         continue

#     img_path = os.path.join(fire_imgs_folder, image_file)
#     frame = cv2.imread(img_path)
#     if frame is None:
#         print(f"Could not read {img_path}")
#         continue

#     frame = cv2.resize(frame, (640, 512))
#     original_frame = frame.copy()

#     ImProc = ImageProcessor(frame)
#     ImProc.preprocessor()
#     ImProc.vbi_idx()
#     ImProc.fi_idx()
#     ImProc.ffi_idx(alpha)
#     ImProc.calc_tf(alpha)
#     ImProc.ffi_binarize()
#     ImProc.erosion()
#     ImProc.dilation()
#     ffi_blurred = ImProc.blur().astype(np.uint8)
#     D_f = cv2.bitwise_and(frame, frame, mask=ffi_blurred)

#     rule1_result = ImProc.rule_1(beta).astype(np.uint8)
#     rule2_result = ImProc.rule_2(R_thresh, B_thresh).astype(np.uint8)
#     rule3_result = ImProc.rule_3().astype(np.uint8)
#     D_s = cv2.bitwise_and(rule1_result, rule2_result)
#     D_s = cv2.bitwise_and(rule3_result, D_s)

#     D_fs_bin = cv2.bitwise_or(ffi_blurred, D_s)
#     D_fs = cv2.bitwise_and(frame, frame, mask=D_fs_bin)
#     E_result_raw = ImProc.wavelet_transform(D_fs, frame)
#     E_result = cv2.resize(E_result_raw, (frame.shape[1], frame.shape[0]))  # (same width and heightwidth, height)


#     D_result = cv2.bitwise_and(D_fs_bin, E_result).astype(np.uint8)
#     final_result = cv2.bitwise_and(frame, frame, mask=D_result)

#     contours, _ = cv2.findContours(D_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     # Segmentation Attempt
#     # Create a color overlay from the binary mask
#     # --- Fill fire regions (enclose all touching fire pixels) ---
#     # Make sure mask is binary and uint8
#     mask = D_result.copy()

#     # Find contours of connected fire regions
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

#     # Create an empty mask and fill each contour
#     filled_mask = np.zeros_like(mask)
#     for cnt in contours:
#         if cv2.contourArea(cnt) > contour_area:  # Skip small specks
#             cv2.drawContours(filled_mask, [cnt], -1, 255, thickness=cv2.FILLED)

#     # Optional: smooth the boundary
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
#     filled_mask = cv2.dilate(filled_mask, kernel, iterations=1)

#     # Create the red overlay
#     colored_mask = np.zeros_like(frame)
#     colored_mask[filled_mask > 0] = [0, 0, 255]
#     # cv2.imshow("coloured mask",colored_mask)
#     segmentation_overlay = cv2.addWeighted(original_frame, 0.7, colored_mask, 0.3, 0)

#     # # --- Convex Hull from Fire Region Points ---
#     # fire_points = np.column_stack(np.where(filled_mask > 0))
#     # fire_points = fire_points[:, ::-1]  # Swap to (x, y)
#     # if len(fire_points) > 2:
#     #     hull = cv2.convexHull(fire_points)
#     #     cv2.polylines(segmentation_overlay, [hull], isClosed=True, color=(255, 255, 255), thickness=2)  # Yellow hull
#     #     # Create transparent overlay and blend
#     #     hull_overlay = np.zeros_like(segmentation_overlay)
#     #     cv2.fillConvexPoly(hull_overlay, hull, (255, 255, 255))  # Yellow fill
#     #     cv2.imshow("Hull overlay",hull_overlay)
#     #     segmentation_overlay = cv2.addWeighted(segmentation_overlay, 0.7, hull_overlay, 0.3, 0)


#     # Save outputs
#     impath = os.path.join(original_imgs_folder, f"Test{frame_count}.png")
#     det_path = os.path.join(detection_folder, f"Test{frame_count}.png")
#     cv2.imwrite(impath, original_frame)
#     cv2.imwrite(det_path, segmentation_overlay)

#     cv2.imshow("Detections", segmentation_overlay)
#     cv2.imshow("Original", original_frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break


#     # segmentation_overlay is the segmented area
#     # origional_frame is the og frame with no ground truths
#     # Set variable ground_truths to be the ground truths 
#     # Convert hull_overlay to a grayscale binary mask (predicted mask)
#     pred_mask = (filled_mask > 0).astype(np.uint8)  


#     # Load the corresponding ground truth mask


#     # Derive matching ground truth filename (with .png extension)
#     mask_file = os.path.splitext(image_file)[0] + ".png"
#     gt_path = os.path.join(ground_truths, mask_file)
#     gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
#     if gt_mask is None:
#         print(f"Could not load ground truth: {gt_path}")
#         continue  # Skip this frame

#     gt_mask = cv2.resize(gt_mask, (640, 512))  # 🔧 Ensure it matches prediction shape
#     gt_mask = (gt_mask > 0).astype(np.uint8)

#     # Flatten and store for global metric calculation
#     gt_flat = gt_mask.flatten()
#     pred_flat = pred_mask.flatten()
#     all_gt.append(gt_flat)
#     all_pred.append(pred_flat)

# # Compute global metrics across all frames
# all_gt_flat = np.concatenate(all_gt)
# all_pred_flat = np.concatenate(all_pred)

# accuracy = accuracy_score(all_gt_flat, all_pred_flat)
# precision = precision_score(all_gt_flat, all_pred_flat, zero_division=0)
# recall = recall_score(all_gt_flat, all_pred_flat, zero_division=0)
# f1 = f1_score(all_gt_flat, all_pred_flat, zero_division=0)

# # Save final metrics
# summary_path = os.path.join(detection_folder, "overall_metrics.txt")
# with open(summary_path, "w") as f:
#     f.write(f"Overall Accuracy:  {accuracy:.4f}\n")
#     f.write(f"Overall Precision: {precision:.4f}\n")
#     f.write(f"Overall Recall:    {recall:.4f}\n")
#     f.write(f"Overall F1 Score:  {f1:.4f}\n")

# print("Metrics calculated across all frames.")
# cv2.destroyAllWindows()


import cv2
import numpy as np
import os
from ImProc_Detect_funcs import ImageProcessor
from datetime import date
from sklearn.cluster import DBSCAN
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# Config
frame_step = 10
fire_imgs_folder = r"U:\Dissertation\Data\FLAME\Images"
ground_truths = r"U:\Dissertation\Data\FLAME\Masks"
detection_folder = r"U:\Dissertation\Data\Detection & Segmentation output\Detected"
original_imgs_folder = r"U:\Dissertation\Data\Detection & Segmentation output\Original"
os.makedirs(detection_folder, exist_ok=True)
os.makedirs(original_imgs_folder, exist_ok=True)

all_gt = []
all_pred = []

# Detection parameters
alpha = 0.5
beta = 20
R_thresh = 70
B_thresh = 200
contour_area = 450

# Get all image files
image_files = sorted([
    f for f in os.listdir(fire_imgs_folder)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
])

def wavelet_mask_from_bgr(frame_bgr):
    """
    Run the wavelet pipeline on ONE BGR frame and return a binary mask (0/255).
    No file iteration, no GUI here.
    """
    # FIX 1: use the function argument
    frame = cv2.resize(frame_bgr, (640, 512))
    original_frame = frame.copy()

    ImProc = ImageProcessor(frame)
    ImProc.preprocessor()
    ImProc.vbi_idx()
    ImProc.fi_idx()
    ImProc.ffi_idx(alpha)
    ImProc.calc_tf(alpha)
    ImProc.ffi_binarize()
    ImProc.erosion()
    ImProc.dilation()
    ffi_blurred = ImProc.blur().astype(np.uint8)

    rule1_result = ImProc.rule_1(beta).astype(np.uint8)
    rule2_result = ImProc.rule_2(R_thresh, B_thresh).astype(np.uint8)
    rule3_result = ImProc.rule_3().astype(np.uint8)
    D_s = cv2.bitwise_and(rule1_result, rule2_result)
    D_s = cv2.bitwise_and(rule3_result, D_s)

    D_fs_bin = cv2.bitwise_or(ffi_blurred, D_s)
    D_fs     = cv2.bitwise_and(frame, frame, mask=D_fs_bin)

    E_result_raw = ImProc.wavelet_transform(D_fs, frame)
    E_result     = cv2.resize(E_result_raw, (frame.shape[1], frame.shape[0]))

    D_result = cv2.bitwise_and(D_fs_bin, E_result).astype(np.uint8)

    # Fill connected regions
    mask = D_result.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(mask)
    for cnt in contours:
        if cv2.contourArea(cnt) > contour_area:
            cv2.drawContours(filled_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    filled_mask = cv2.dilate(filled_mask, kernel, iterations=1)

    # Return 0/255 mask
    pred_mask = (filled_mask > 0).astype(np.uint8) * 255
    return pred_mask

if __name__ == "__main__":
    # Process each image (normal interactive run)
    for frame_count, image_file in enumerate(image_files):
        if frame_count % frame_step != 0:
            continue

        img_path = os.path.join(fire_imgs_folder, image_file)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Could not read {img_path}")
            continue

        pred_mask = wavelet_mask_from_bgr(frame)

        # Optional overlay/visualisation
        colored_mask = np.zeros_like(frame)
        colored_mask[pred_mask > 0] = [0, 0, 255]
        overlay = cv2.addWeighted(frame, 0.7, colored_mask, 0.3, 0)

        cv2.imshow("Detections", overlay)
        cv2.imshow("Original", cv2.resize(frame, (640, 512)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
