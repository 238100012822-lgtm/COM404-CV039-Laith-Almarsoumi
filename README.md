# COM404 – CV-039: Counting blood cells by segmentation

**Student:** Laith Faeq Khalil Ahmed Al-Marsoumi
**Course:** COM404 – Computer Vision (individual project)

## 1. Problem
Counting red blood cells (RBC) and white blood cells (WBC) in a blood-smear image by hand is slow.
This project counts them automatically with **classical image processing only** (no deep learning):
colour segmentation in HSV, connected components and simple area rules.

## 2. Data
**BCCD Dataset** – 364 blood-smear images (640×480) with XML bounding boxes for RBC, WBC and Platelets.
Source: <https://github.com/Shenggan/BCCD_Dataset> (MIT licence).
Totals in the XML files: 4155 RBC, 372 WBC, 361 Platelets.
The XML boxes are used as ground truth. The official split in `BCCD/ImageSets/Main` is used:
train 205, val 87, test 72 images. **Parameters were tuned on train only; test is used only for the final numbers.**

## 3. Method
For every image (`src/cells.py`):
1. **Smooth** with a 5×5 Gaussian blur.
2. **k-means (k = 3) in HSV** on the Saturation and Value of every pixel. Clusters are sorted by saturation:
   background (lowest S), red cells (middle), WBC nucleus (highest S, purple stain).
   Hue is not used because it is unstable for the very pale (low-saturation) pixels.
3. **WBC:** take the nucleus cluster → opening 3×3 (remove dots) → closing 25×25 (join the lobes of one nucleus)
   → connected components → keep blobs ≥ 3500 px → box around the blob + 20 px margin (to cover the cytoplasm).
4. **RBC:** take the red-cell cluster → erase the WBC boxes → fill holes (the pale cell centres)
   → opening 7×7 (cut thin bridges) → connected components → drop blobs < 3000 px.
   **Area rule for touching cells:** a blob of area *A* counts as `max(1, round(A / 12000))` cells.
5. **Evaluation** (`src/run.py`): compare counts with the number of annotated boxes (MAE),
   and match predicted WBC boxes to true WBC boxes greedily by IoU.

Parameter search: `src/tune.py` (grid search on the train split, lowest MAE).

## 4. How to run
```bash
# 1) get the code and the data
git clone https://github.com/<your-user>/COM404-CV039-Laith-Almarsoumi.git
cd COM404-CV039-Laith-Almarsoumi
git clone https://github.com/Shenggan/BCCD_Dataset.git
pip install -r requirements.txt

# 2) (optional) re-tune the parameters on the train split  (~2-3 min)
python src/tune.py --data BCCD_Dataset/BCCD

# 3) run on all splits and write everything into results/  (~20 s)
python src/run.py --data BCCD_Dataset/BCCD --out results
```
Tested with Python 3.13, OpenCV 4.x/5.x, NumPy 2.x, Matplotlib 3.x.

## 5. Results (real run, all 364 images)

| split | images | mean true RBC | mean pred RBC | **RBC MAE** | RBC MAE of baseline* | corr(pred,true) | **WBC MAE** | WBC count exact | **WBC mean IoU** | WBC IoU ≥ 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 205 | 11.62 | 11.69 | 3.05 | 2.94 | 0.09 | 0.039 | 98.0 % | 0.785 | 98.6 % |
| val   |  87 | 11.13 | 11.48 | 3.30 | 3.61 | 0.19 | 0.011 | 98.9 % | 0.807 | 100 % |
| **test** | **72** | 11.18 | 11.14 | **3.10** | 3.15 | 0.13 | **0.056** | 94.4 % | **0.811** | 100 % |

\*Baseline = always predict the mean RBC count of the train split (12).

Files in `results/`:
- `summary.csv` – the table above
- `per_image_train.csv`, `per_image_val.csv`, `per_image_test.csv` – counts for every image
- `overlays/` – 8 test images. Red outline = detected RBC region (number = cells counted in it),
  yellow = annotated RBC box, green = annotated WBC box, blue = predicted WBC box
- `figures/test_rbc_scatter_wbc_iou.png`, `figures/test_rbc_error_hist.png`

### Short analysis
- **WBC works very well**: the purple nucleus is the most saturated colour in the image, so one k-means cluster
  isolates it. On test, 68/72 images have the exact WBC count and every true WBC is found with IoU ≥ 0.5 (mean 0.81).
  The 4 count errors are images with no WBC box, but looking at them shows a real white cell in each one
  (a missing annotation, not a false detection).
- **RBC count error is about 3 cells per image (≈ 28 %)**, which is no better than the simple mean baseline,
  and the correlation with the annotated count is weak (0.13).
  Two reasons: (1) red cells overlap a lot, so the area rule can merge or split them wrongly;
  (2) the **ground truth is incomplete**: on the test images ≈ 40 % of the pixels segmented as red cells lie
  outside every annotated box (cells not labelled), some cells have two boxes, and 2 test images have 0 RBC boxes.
  So the RBC "error" is partly an annotation error. The overlays show both cases.

### Limitations
- Fixed area constants (12000 px per cell) assume one magnification; a different microscope needs re-tuning.
- The area rule cannot separate heavily overlapping cells; a watershed on the distance transform could help.
- Cells cut by the image border (< 3000 px) are ignored, but the annotations often count them.
- Platelets are not counted. Only one dataset is tested.

## 6. Files
```
src/cells.py   core functions (segmentation, counting, IoU)
src/run.py     runs the pipeline and writes results/
src/tune.py    grid search of the parameters on the train split
results/       tables, overlays, figures
report/COM404-CV039-report.pdf   2-page report
report/make_report.py           rebuilds the PDF (pip install reportlab)
```

## 7. Sources and AI statement
- Data: BCCD Dataset, Shenggan, <https://github.com/Shenggan/BCCD_Dataset>, MIT licence.
- Libraries: OpenCV (`cv2.kmeans`, `cv2.connectedComponentsWithStats`, morphology), NumPy, Matplotlib.
- No code was copied from other projects.
- **AI tools were used** (Claude, by Anthropic) to help write and comment the code, run the experiments
  and draft this README and the report. The student reviewed the code and can explain every line.
