# Enhancement and Segmentation of Handwritten Prescription Images

DIP Lab semester project (CEN/CEL 444), Husna Rahman. Advanced Databases lab: horizontal fragmentation of the results table (added in the last step).

## Folder layout

```
dip-prescription/
  src/preprocess.py     Step 2: grayscale, median filter, skew correction (projection profile)
  src/enhance.py        Step 3: CUSTOM illumination correction (background division) + CLAHE
  src/segment.py        Step 4: CUSTOM Sauvola + line/word segmentation     (next)
  src/metrics.py        Step 5: PSNR, MSE, SSIM, F-measure                  (next)
  dataset/real/         your prescription photos  (p01_clean.jpg, p01_shadow.jpg, ...)
  dataset/dibco/        DIBCO images + ground-truth masks
  dataset/synthetic/    degraded copies made by code
  outputs/              all results (images, tables, plots)
  run_step1.py          runs preprocessing + enhancement on dataset/real/
  make_test_image.py    makes one fake prescription photo for testing
```

## How to run

```
pip install -r requirements.txt
python make_test_image.py        # optional: only if you have no photos yet
python run_step1.py              # results appear in outputs/step1/
```

## Progress

- [x] Step 2 Preprocessing (grayscale, median, skew)
- [x] Step 3 Enhancement (custom illumination correction, CLAHE)
- [ ] Step 4 Segmentation (custom Sauvola with integral images, Otsu baseline, line/word split)
- [ ] Step 5 Evaluation (PSNR/MSE/SSIM on synthetic set, F-measure on DIBCO, window/k sweeps)
- [ ] ADB: Results table fragmented horizontally by source (real / dibco / synthetic)
