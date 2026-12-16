# DIP Prescription Reader Project

**Digital Image Processing Lab (CEN 444) – Semester Project**
**Student:** Husna Rahman (01-134232-217), BSCS 7-A, Bahria University Islamabad
**Instructor:** Ihtisham Ullah

This project cleans phone photos of handwritten doctor prescriptions and splits the writing into lines and words.
It is the DIP part of the proposal *"Bilingual Smart Prescription Reader and Medication Reminder App"*.

## Pipeline

| Step | File | What it does |
|---|---|---|
| 1 | `step1_enhancement.py` | Grayscale, resize, Gaussian / median / Butterworth (FFT) filters, illumination (shadow) correction, skew correction, CLAHE |
| 2 | `step2_binarization.py` | Custom Niblack and Sauvola local thresholding (checked against scikit-image), speck removal |
| 3 | `step3_segmentation.py` | Text lines (projection profile + valley split) and words (dilation + connected components) |
| 4 | `step4_evaluation.py` | MSE / PSNR / SSIM, F-measure on H-DIBCO 2016, parameter sweeps, speed test |

## Main results

| Test | Result |
|---|---|
| Synthetic shadow + noise (6 photos) | PSNR 6.07 → 23.81 dB, SSIM 0.407 → 0.665 |
| H-DIBCO 2016 binarization (10 images) | Sauvola F = 84.84, Niblack F = 43.76 |
| Best Sauvola settings (sweep) | k = 0.2, window = 41 |
| Custom Sauvola vs scikit-image | 100% same pixels, about 2× faster |

## How to run

Install the libraries:

```
pip install opencv-python numpy matplotlib scikit-image
```

Run the steps in order from the project folder:

```
py step1_enhancement.py
py step2_binarization.py
py step3_segmentation.py
py step4_evaluation.py
```

Each step reads the output folder of the previous step and saves its own results in `outputs/`.

## Dataset

- `dataset/real/` – prescription photos (clean, dim, shadow). Photos showing patient or doctor names are not included for privacy.
- `dataset/dibco/` – H-DIBCO 2016 images with ground truth (`1.bmp` + `1_gt.bmp` …). Download from the official H-DIBCO 2016 site: https://vc.ee.duth.gr/h-dibco2016

## Libraries

Python 3, OpenCV, NumPy, Matplotlib, scikit-image
