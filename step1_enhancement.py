import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# STEP 1: IMAGE PREPROCESSING & ENHANCEMENT  (Proposal, Step 2a and 2b)
# Goal: make phone photos of prescriptions clean, straight and evenly lit
# This file processes ALL photos in dataset/real one by one.
# =====================================================================

INPUT_FOLDER = "dataset/real"
OUTPUT_FOLDER = "outputs/enhancement"    
os.makedirs(OUTPUT_FOLDER, exist_ok=True) 

# Only these photos open on screen (all photos are still processed and saved)
SHOW_PHOTOS = ["p01_shadow", "p03_dim", "dibco03","p06_dim"]
# ---------------------------------------------------------------------
# Functions (only for the methods we wrote ourselves, like Lab 11)
# ---------------------------------------------------------------------

# Butterworth low-pass filter (frequency domain)
# Noise = fast changes = HIGH frequencies. The filter keeps low frequencies and
# smoothly removes high ones:   H(u,v) = 1 / (1 + (D(u,v) / D0)^(2n))

def butterworth_lowpass(gray, D0=80, n=2):
    F = np.fft.fftshift(np.fft.fft2(gray))          # Fourier transform, low freq in centre
    rows, cols = gray.shape
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U ** 2 + V ** 2)                    # distance of each frequency from centre
    H = 1 / (1 + (D / D0) ** (2 * n))               # Butterworth mask
    filtered = np.fft.ifft2(np.fft.ifftshift(F * H))  # multiply, then inverse Fourier
    return np.clip(np.abs(filtered), 0, 255).astype(np.uint8)


# Illumination correction (CUSTOM ALGORITHM 1) - removes shadows
def illumination_correction(gray, kernel_size=41):
    # a. Big morphological CLOSING removes thin dark pen strokes -> only paper + shadow left
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # b. Light MULTIPLIES (shadow = paper x 0.5), so DIVIDING by the background cancels it
    corrected = gray.astype(np.float32) / (background.astype(np.float32) + 1)
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)
    return corrected, background


# Skew angle with the projection profile
def find_skew_angle(gray):
    # a. Rough black/white image (Otsu). INV = ink becomes 1, paper 0
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.resize(binary, None, fx=0.5, fy=0.5)      # smaller = faster
    h, w = binary.shape
    best_angle = 0
    best_score = 0
    # b. Try every angle from -35 to +35 degrees (half a degree at a time)
    for angle in np.arange(-35, 35.5, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rotated = cv2.warpAffine(binary, M, (w, h))
        row_sums = np.sum(rotated, axis=1)          # c. ink pixels in every ROW
        score = np.var(row_sums)                    # d. straight lines -> HIGH variance
        if score > best_score:
            best_score = score
            best_angle = angle
    # e. Answer at the edge (-35 / +35) is probably wrong -> do not rotate
    if abs(best_angle) >= 34.5:
        best_angle = 0
    return best_angle


# ---------------------------------------------------------------------
# Main loop: do every step for every photo
# ---------------------------------------------------------------------
photo_files = sorted(os.listdir(INPUT_FOLDER))
print("=== Step 1: Enhancement ===")
print("Photo           Shape          Skew angle")

for file_name in photo_files:

    photo_name = os.path.splitext(file_name)[0]     # "p01_shadow.jpeg" -> "p01_shadow"

    # 1. Grayscale conversion: load in grayscale mode (0)
    img = cv2.imread(os.path.join(INPUT_FOLDER, file_name), 0)
   
    # If OpenCV cannot open the file, it is not an image -> skip it
    if img is None:
        continue

    # Phone photos are very big, so resize so the longest side is 1600 pixels
    scale = 1600 / max(img.shape)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale)

    # 2. Noise removal: three filters from the proposal
    gaussian_img = cv2.GaussianBlur(img, (3, 3), 0)  # 2a. weighted average, blurs edges a bit
    median_img = cv2.medianBlur(img, 3)              # 2b. middle value, keeps edges (USED next)
    butterworth_img = butterworth_lowpass(img)       # 2c. frequency-domain low-pass

    # 3. Illumination correction (shadow removal)
    corrected_img, background_img = illumination_correction(median_img)

     # 4. Skew correction: find the angle automatically
    angle = find_skew_angle(corrected_img)

    h, w = corrected_img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    straight_img = cv2.warpAffine(corrected_img, M, (w, h), borderValue=255)  # white corners

    # 5. CLAHE: contrast improved tile by tile (8x8), clip limit 2.0 stops noise boosting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(straight_img)

    # 6. Save every step: <photo>_<step number>_<what was done>.png
    prefix = os.path.join(OUTPUT_FOLDER, photo_name)
    cv2.imwrite(prefix + "_1_grayscale.png", img)
    cv2.imwrite(prefix + "_2_median_filtered.png", median_img)
    cv2.imwrite(prefix + "_3_background.png", background_img)
    cv2.imwrite(prefix + "_4_illumination_corrected.png", corrected_img)
    cv2.imwrite(prefix + "_5_deskewed.png", straight_img)      # used by step2_binarization.py
    cv2.imwrite(prefix + "_6_clahe.png", clahe_img)

    print(f"{photo_name:15} {str(img.shape):14} {angle} deg")

    images = [img, gaussian_img, median_img, butterworth_img,
              background_img, corrected_img, straight_img, clahe_img]
   
    titles = ["1. Grayscale", "2a. Gaussian filter", "2b. Median filter (used)",
              "2c. Butterworth low-pass", "3a. Background (paper + shadow)",
              "3b. Illumination corrected", f"4. Skew corrected ({angle} deg)", "5. CLAHE"]

    plt.figure(figsize=(12,8))
    for i in range(8):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i], cmap='gray', vmin=0, vmax=255)
        plt.title(titles[i], fontsize=9)     # smaller title text
        plt.axis('off')

    plt.suptitle(photo_name)
    plt.tight_layout()
    plt.savefig(prefix + "_enhancement_steps.png", dpi=130)

    if photo_name in SHOW_PHOTOS:
        plt.show()          # open the window only for the chosen photos
    else:
        plt.close()         # do not open, just close (the figure is already saved)

print("\nAll photos saved in:", OUTPUT_FOLDER)