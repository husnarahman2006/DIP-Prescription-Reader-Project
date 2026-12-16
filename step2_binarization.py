import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola, threshold_niblack

# =====================================================================
# STEP 2: BINARIZATION (black ink on white paper)   (Proposal, Step 2b)
# Goal: keep only the real ink, remove paper grain, bleed-through and specks
# Input : outputs/enhancement/<photo>_5_deskewed.png  (made by step1_enhancement.py)
# Output: outputs/binarization/
# =====================================================================

INPUT_FOLDER = "outputs/enhancement"
OUTPUT_FOLDER = "outputs/binarization"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)          # create the folder if it is missing

WINDOW = 41        # w: size of the local window (41 x 41 pixels) around every pixel
K = 0.2            # k: how strict the threshold is
R = 128            # R: maximum possible standard deviation (half of 255), used by Sauvola
MIN_SPECK = 15     # ink pieces smaller than 15 pixels are treated as noise dots

# Only these photos open on screen (all photos are still processed and saved)
SHOW_PHOTOS = ["p01_shadow", "p03_dim", "dibco03","p06_dim"]

# ---------------------------------------------------------------------
# Functions (our own methods, like Lab 11)
# ---------------------------------------------------------------------

# Local mean (m) and local standard deviation (s) of every pixel
# m = average brightness in the window, s = how much the brightness changes in the window
def local_mean_std(gray, w):
    img = gray.astype(np.float64)
    m = cv2.blur(img, (w, w))                      # average filter (Lab 7) = local mean
    m_sq = cv2.blur(img * img, (w, w))             # local mean of the squared pixels
    s = np.sqrt(np.maximum(m_sq - m * m, 0))       # std = sqrt( mean(x^2) - mean(x)^2 )
    return m, s


# NIBLACK (CUSTOM): threshold T = m - k * s
# Problem: on plain paper s is almost 0, so T is close to m and paper grain becomes "ink"
def niblack_threshold(gray, w, k):
    m, s = local_mean_std(gray, w)
    return m - k * s


# SAUVOLA (CUSTOM ALGORITHM 2): threshold T = m * (1 + k * (s / R - 1))
# On plain paper s is small -> (s/R - 1) is close to -1 -> T drops well below the paper
# brightness, so grain and light bleed-through stay white. Near real ink s is big -> T rises.
def sauvola_threshold(gray, w, k, R):
    m, s = local_mean_std(gray, w)
    return m * (1 + k * (s / R - 1))


# Morphological cleaning (AREA OPENING): remove ink pieces smaller than min_size pixels
def remove_specks(binary, min_size):
    ink = (binary == 0).astype(np.uint8)            # ink = 1, paper = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    cleaned = np.full(binary.shape, 255, np.uint8)  # start with a fully white page
    removed = 0
    for i in range(1, count):                       # label 0 is the background, skip it
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == i] = 0                # big piece -> real ink, keep it black
        else:
            removed += 1                            # small piece -> noise dot, leave white
    return cleaned, removed


# ---------------------------------------------------------------------
# Main loop: binarize every image made by Step 1
# ---------------------------------------------------------------------
print("=== Step 2: Binarization ===")
print("Photo           Ink %   Specks removed   Sauvola match   Niblack match")

for file_name in sorted(os.listdir(INPUT_FOLDER)):

    # Only use the straightened images from Step 1
    if not file_name.endswith("_5_deskewed.png"):
        continue

    photo_name = file_name.replace("_5_deskewed.png", "")     # "p01_shadow"

    # 1. Load the Step 1 result in grayscale
    img = cv2.imread(os.path.join(INPUT_FOLDER, file_name), 0)
    if img is None:
        continue

    # 2. Niblack (custom): pixel darker than its threshold -> ink (0), else paper (255)
    T_niblack = niblack_threshold(img, WINDOW, K)
    niblack_img = np.where(img <= T_niblack, 0, 255).astype(np.uint8)

    # 3. Sauvola (custom)
    T_sauvola = sauvola_threshold(img, WINDOW, K, R)
    sauvola_img = np.where(img <= T_sauvola, 0, 255).astype(np.uint8)

    # 4. Compare our versions with the ready-made scikit-image versions (like Lab 11)
    T_sauvola_lib = threshold_sauvola(img, window_size=WINDOW, k=K, r=R)
    T_niblack_lib = threshold_niblack(img, window_size=WINDOW, k=K)
    sauvola_lib_img = np.where(img <= T_sauvola_lib, 0, 255).astype(np.uint8)
    niblack_lib_img = np.where(img <= T_niblack_lib, 0, 255).astype(np.uint8)

    sauvola_match = np.mean(sauvola_img == sauvola_lib_img) * 100   # % pixels that are the same
    niblack_match = np.mean(niblack_img == niblack_lib_img) * 100

    # 5. Remove small noise dots from the Sauvola result
    clean_img, removed = remove_specks(sauvola_img, MIN_SPECK)

    ink_percent = np.mean(clean_img == 0) * 100      # how much of the page is ink

    print(f"{photo_name:15} {ink_percent:5.1f}   {removed:14}   {sauvola_match:12.2f}%   {niblack_match:12.2f}%")

    # 6. Save the results
    prefix = os.path.join(OUTPUT_FOLDER, photo_name)
    cv2.imwrite(prefix + "_1_niblack.png", niblack_img)
    cv2.imwrite(prefix + "_2_sauvola.png", sauvola_img)
    cv2.imwrite(prefix + "_3_sauvola_cleaned.png", clean_img)     # used by step3_segmentation.py

    # 7. Show the steps side by side
    images = [img, niblack_img, sauvola_img, clean_img]
    titles = ["1. Input (Step 1 result)", "2. Niblack (custom)",
              "3. Sauvola (custom)", f"4. Sauvola + specks removed ({removed})"]

    plt.figure(figsize=(12, 8))
    for i in range(4):
        plt.subplot(2, 2, i + 1)
        plt.imshow(images[i], cmap='gray', vmin=0, vmax=255)
        plt.title(titles[i], fontsize=9)
        plt.axis('off')
    plt.suptitle(photo_name)
    plt.tight_layout()
    plt.savefig(prefix + "_binarization_steps.png", dpi=130)
    
    if photo_name in SHOW_PHOTOS:
        plt.show()          # open the window only for the chosen photos
    else:
        plt.close()         # do not open, just close (the figure is already saved)

print("\nAll results saved in:", OUTPUT_FOLDER)