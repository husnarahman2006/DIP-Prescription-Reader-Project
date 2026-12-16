import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from skimage.filters import threshold_sauvola

# =====================================================================
# STEP 4: EVALUATION   (Proposal, Section 5: Performance Metrics)
#   Part A: Restoration quality  -> MSE, PSNR, SSIM on synthetically degraded photos
#   Part B: Binarization quality -> F-measure on DIBCO (compared with ground truth)
#   Part C: Trade-off sweeps     -> Sauvola k and window, median kernel size
#   Part D: Custom vs library    -> speed of our Sauvola vs scikit-image
# Output: outputs/evaluation/  (graphs + results.txt for the report)
# =====================================================================

REAL_FOLDER = "dataset/real"
DIBCO_FOLDER = "dataset/dibco"
OUTPUT_FOLDER = "outputs/evaluation"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

report = open(os.path.join(OUTPUT_FOLDER, "results.txt"), "w")   # every result is also saved here

def say(text=""):
    print(text)                      # show on screen
    report.write(text + "\n")        # and save in results.txt


# ---------------------------------------------------------------------
# Functions (same methods as Steps 1 and 2, copied here so this file runs alone)
# ---------------------------------------------------------------------

# Illumination correction (Step 1): background by closing, then divide
def illumination_correction(gray, kernel_size=41):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    corrected = gray.astype(np.float32) / (background.astype(np.float32) + 1)
    return np.clip(corrected * 255, 0, 255).astype(np.uint8)


# Local mean and standard deviation (Step 2)
def local_mean_std(gray, w):
    img = gray.astype(np.float64)
    m = cv2.blur(img, (w, w))
    m_sq = cv2.blur(img * img, (w, w))
    s = np.sqrt(np.maximum(m_sq - m * m, 0))
    return m, s


# Sauvola and Niblack (Step 2): return the black/white image (ink = 0, paper = 255)
def sauvola(gray, w=41, k=0.2, R=128):
    m, s = local_mean_std(gray, w)
    T = m * (1 + k * (s / R - 1))
    return np.where(gray <= T, 0, 255).astype(np.uint8)


def niblack(gray, w=41, k=1.0):
    m, s = local_mean_std(gray, w)
    T = m - k * s
    return np.where(gray <= T, 0, 255).astype(np.uint8)


# MSE and PSNR written by hand (formulas from the lecture)
#   MSE  = average of (reference - test)^2
#   PSNR = 10 * log10(255^2 / MSE)   -> higher = closer to the reference
def mse(a, b):
    return np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)


def psnr(a, b):
    e = mse(a, b)
    if e == 0:
        return 100.0                 # identical images
    return 10 * np.log10(255 ** 2 / e)


# F-measure for binarization: how well our ink pixels match the ground-truth ink pixels
#   Precision = correct ink / all ink we found      (how much of OUR ink is real)
#   Recall    = correct ink / all real ink          (how much of the REAL ink we found)
#   F-measure = 2 * P * R / (P + R)                  (one number, 100 = perfect)
def f_measure(result, gt):
    ours = (result == 0)
    truth = (gt == 0)
    tp = np.sum(ours & truth)                         # ink in both = correct
    precision = tp / max(np.sum(ours), 1)
    recall = tp / max(np.sum(truth), 1)
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2 * precision * recall / (precision + recall) * 100, precision, recall


# ---------------------------------------------------------------------
# PART A: Restoration quality on synthetic photos (MSE, PSNR, SSIM)
# PSNR/SSIM need a clean reference, so we make our own pairs:
#   reference = clean photo after Step 1 (the "perfect" answer)
#   degraded  = clean photo + fake shadow + camera noise (a bad phone photo)
#   restored  = degraded photo after Step 1 (our method)
# If our method works, "restored" should be much closer to "reference" than "degraded".
# ---------------------------------------------------------------------
say("=== PART A: Restoration quality (synthetic shadow + noise) ===")
say("Photo        MSE before  MSE after   PSNR before  PSNR after  SSIM before  SSIM after")

np.random.seed(0)                                   # same random noise every run
psnr_before_all, psnr_after_all, ssim_before_all, ssim_after_all = [], [], [], []
example = None

for file_name in sorted(os.listdir(REAL_FOLDER)):
    if "_clean" not in file_name:                   # only the clean photos are used
        continue
    gray = cv2.imread(os.path.join(REAL_FOLDER, file_name), 0)
    if gray is None:
        continue
    scale = 1000 / max(gray.shape)                  # smaller = faster
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    h, w = gray.shape

    # 1. Reference: the clean photo through Step 1
    reference = illumination_correction(cv2.medianBlur(gray, 3))

    # 2. Degrade it: a shadow that goes from dark (left) to bright (right), plus noise
    shadow = np.tile(np.linspace(0.35, 1.0, w), (h, 1))          # light multiplies
    noise = np.random.normal(0, 8, (h, w))                         # Gaussian camera noise
    degraded = np.clip(gray * shadow + noise, 0, 255).astype(np.uint8)

    # 3. Restore it with Step 1 (median filter + illumination correction)
    restored = illumination_correction(cv2.medianBlur(degraded, 3))

    # 4. Measure: degraded vs reference (before) and restored vs reference (after)
    mse_b, mse_a = mse(reference, degraded), mse(reference, restored)
    psnr_b, psnr_a = psnr(reference, degraded), psnr(reference, restored)
    ssim_b = structural_similarity(reference, degraded, data_range=255)
    ssim_a = structural_similarity(reference, restored, data_range=255)
    psnr_before_all.append(psnr_b); psnr_after_all.append(psnr_a)
    ssim_before_all.append(ssim_b); ssim_after_all.append(ssim_a)

    name = file_name.split(".")[0]
    say(f"{name:12} {mse_b:10.1f} {mse_a:10.1f} {psnr_b:11.2f} {psnr_a:11.2f} {ssim_b:12.3f} {ssim_a:11.3f}")

    if example is None:
        example = (name, reference, degraded, restored, psnr_b, psnr_a, ssim_b, ssim_a)
        # Check: our hand-written PSNR must equal the scikit-image PSNR
        lib = peak_signal_noise_ratio(reference, restored, data_range=255)
        check_line = f"(Check: our PSNR {psnr_a:.4f} dB, scikit-image PSNR {lib:.4f} dB)"

if len(psnr_before_all) > 0:
    say(f"AVERAGE      {'':10} {'':10} {np.mean(psnr_before_all):11.2f} {np.mean(psnr_after_all):11.2f} "
        f"{np.mean(ssim_before_all):12.3f} {np.mean(ssim_after_all):11.3f}")
    say(check_line)

    name, reference, degraded, restored, pb, pa, sb, sa = example
    plt.figure(figsize=(12, 5))
    for i, (im, title) in enumerate([(reference, "1. Reference (clean + Step 1)"),
                                     (degraded, f"2. Degraded\nPSNR {pb:.1f} dB, SSIM {sb:.2f}"),
                                     (restored, f"3. Restored by Step 1\nPSNR {pa:.1f} dB, SSIM {sa:.2f}")]):
        plt.subplot(1, 3, i + 1)
        plt.imshow(im, cmap='gray', vmin=0, vmax=255)
        plt.title(title, fontsize=9)
        plt.axis('off')
    plt.suptitle(f"Part A: restoration on {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "A_restoration_example.png"), dpi=130)
    plt.show()


# ---------------------------------------------------------------------
# PART C1: Trade-off sweep, median kernel size vs restoration quality
# A bigger median removes more noise but also thin pen strokes.
# ---------------------------------------------------------------------
say("\n=== PART C1: Median kernel size vs PSNR / SSIM (average of clean photos) ===")
kernel_sizes = [1, 3, 5, 7, 9]                       # 1 = no filter
sweep_psnr, sweep_ssim = [], []
np.random.seed(0)
pairs = []
for file_name in sorted(os.listdir(REAL_FOLDER)):
    if "_clean" not in file_name:
        continue
    gray = cv2.imread(os.path.join(REAL_FOLDER, file_name), 0)
    if gray is None:
        continue
    scale = 1000 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    h, w = gray.shape
    shadow = np.tile(np.linspace(0.35, 1.0, w), (h, 1))
    degraded = np.clip(gray * shadow + np.random.normal(0, 8, (h, w)), 0, 255).astype(np.uint8)
    pairs.append((illumination_correction(cv2.medianBlur(gray, 3)), degraded))

for ks in kernel_sizes:
    p_list, s_list = [], []
    for reference, degraded in pairs:
        filtered = degraded if ks == 1 else cv2.medianBlur(degraded, ks)
        restored = illumination_correction(filtered)
        p_list.append(psnr(reference, restored))
        s_list.append(structural_similarity(reference, restored, data_range=255))
    sweep_psnr.append(np.mean(p_list)); sweep_ssim.append(np.mean(s_list))
    say(f"median {ks}x{ks}:  PSNR {sweep_psnr[-1]:6.2f} dB   SSIM {sweep_ssim[-1]:.3f}")


# ---------------------------------------------------------------------
# PART B + C2: Binarization on DIBCO (F-measure against ground truth)
# Every image "N" has an answer key "N_gt" (any image format).
# No resize and no rotation, so every pixel stays in the same place as in the answer key.
# ---------------------------------------------------------------------
say("\n=== PART B: Binarization F-measure on DIBCO (ground truth) ===")

pairs_dibco = []
files = os.listdir(DIBCO_FOLDER) if os.path.isdir(DIBCO_FOLDER) else []
for gt_name in sorted(files):
    if "_gt" not in gt_name.lower():
        continue
    base = gt_name.lower().split("_gt")[0]                     # "1_gt.bmp" -> "1"
    image_name = None
    for f in files:                                            # find "1.bmp" / "1.jpg" ...
        if "_gt" not in f.lower() and os.path.splitext(f)[0].lower() == base:
            image_name = f
    if image_name is None:
        continue
    gray = cv2.imread(os.path.join(DIBCO_FOLDER, image_name), 0)
    gt = cv2.imread(os.path.join(DIBCO_FOLDER, gt_name), 0)
    if gray is None or gt is None or gray.shape != gt.shape:
        continue
    gt = np.where(gt < 128, 0, 255).astype(np.uint8)            # make the answer key pure black/white
    if np.mean(gt == 0) > 0.5:                                   # if ink is white in this file, flip it
        gt = 255 - gt
    pairs_dibco.append((base, gray, gt))

if len(pairs_dibco) == 0:
    say("No DIBCO pairs found. Put the images and their answer keys in dataset/dibco,")
    say("for example 1.bmp + 1_gt.bmp, 2.bmp + 2_gt.bmp ... and run again.")
else:
    say("Image   Niblack F   Sauvola F   Sauvola P   Sauvola R")
    f_nib_all, f_sau_all = [], []
    for base, gray, gt in pairs_dibco:
        prepared = illumination_correction(cv2.medianBlur(gray, 3))   # Step 1 without resize/rotation
        f_n, _, _ = f_measure(niblack(prepared), gt)
        f_s, p_s, r_s = f_measure(sauvola(prepared), gt)
        f_nib_all.append(f_n); f_sau_all.append(f_s)
        say(f"{base:7} {f_n:9.2f}   {f_s:9.2f}   {p_s * 100:9.2f}   {r_s * 100:9.2f}")
    say(f"AVERAGE {np.mean(f_nib_all):9.2f}   {np.mean(f_sau_all):9.2f}")

    # PART C2: Sauvola k sweep and window sweep (average F-measure over all DIBCO images)
    say("\n=== PART C2: Sauvola k and window size vs F-measure (DIBCO average) ===")
    k_values = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    k_scores = []
    for k in k_values:
        scores = [f_measure(sauvola(illumination_correction(cv2.medianBlur(g, 3)), 41, k), t)[0]
                  for _, g, t in pairs_dibco]
        k_scores.append(np.mean(scores))
        say(f"k = {k:4}  (window 41):  F = {k_scores[-1]:.2f}")
    w_values = [15, 25, 41, 61, 81]
    w_scores = []
    for wv in w_values:
        scores = [f_measure(sauvola(illumination_correction(cv2.medianBlur(g, 3)), wv, 0.2), t)[0]
                  for _, g, t in pairs_dibco]
        w_scores.append(np.mean(scores))
        say(f"window = {wv:3} (k 0.2):    F = {w_scores[-1]:.2f}")
    say(f"Best k = {k_values[int(np.argmax(k_scores))]},  best window = {w_values[int(np.argmax(w_scores))]}")

    # Example figure: image, answer key, Niblack, Sauvola
    base, gray, gt = pairs_dibco[0]
    prepared = illumination_correction(cv2.medianBlur(gray, 3))
    plt.figure(figsize=(12, 6))
    for i, (im, title) in enumerate([(gray, "1. DIBCO image"), (gt, "2. Ground truth (answer key)"),
                                     (niblack(prepared), f"3. Niblack  F = {f_measure(niblack(prepared), gt)[0]:.1f}"),
                                     (sauvola(prepared), f"4. Sauvola  F = {f_measure(sauvola(prepared), gt)[0]:.1f}")]):
        plt.subplot(2, 2, i + 1)
        plt.imshow(im, cmap='gray', vmin=0, vmax=255)
        plt.title(title, fontsize=9)
        plt.axis('off')
    plt.suptitle(f"Part B: binarization vs ground truth (DIBCO {base})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "B_dibco_example.png"), dpi=130)
    plt.show()


# ---------------------------------------------------------------------
# Graphs for the trade-offs (one figure)
# ---------------------------------------------------------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.plot(kernel_sizes, sweep_psnr, 'o-')
plt.title("Median kernel size vs PSNR", fontsize=9)
plt.xlabel("kernel size"); plt.ylabel("PSNR (dB)")
if len(pairs_dibco) > 0:
    plt.subplot(1, 3, 2)
    plt.plot(k_values, k_scores, 'o-')
    plt.title("Sauvola k vs F-measure (DIBCO)", fontsize=9)
    plt.xlabel("k"); plt.ylabel("F-measure")
    plt.subplot(1, 3, 3)
    plt.plot(w_values, w_scores, 'o-')
    plt.title("Sauvola window vs F-measure (DIBCO)", fontsize=9)
    plt.xlabel("window size"); plt.ylabel("F-measure")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "C_tradeoff_graphs.png"), dpi=130)
plt.show()


# ---------------------------------------------------------------------
# PART D: Custom vs library, speed (same result was already 100% in Step 2)
# ---------------------------------------------------------------------
say("\n=== PART D: Speed, our Sauvola vs scikit-image ===")

# Use the first file that is really an image
for file_name in sorted(os.listdir(REAL_FOLDER)):
    gray = cv2.imread(os.path.join(REAL_FOLDER, file_name), 0)
    if gray is not None:
        break

start = time.time()
for _ in range(5):
    sauvola(gray)
ours = (time.time() - start) / 5
start = time.time()
for _ in range(5):
    threshold_sauvola(gray, window_size=41, k=0.2, r=128)
lib = (time.time() - start) / 5
say(f"Image size {gray.shape}:  ours {ours * 1000:.1f} ms,  scikit-image {lib * 1000:.1f} ms")

report.close()
print("\nAll results saved in:", OUTPUT_FOLDER)