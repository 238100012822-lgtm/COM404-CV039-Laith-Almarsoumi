"""
tune.py - Choose the area parameters using the TRAIN split only.
The test split is never used here, so the test results are fair.
Usage: python src/tune.py --data <path-to-BCCD folder>
"""
import argparse, os, sys, itertools
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cells

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="BCCD_Dataset/BCCD")
args = ap.parse_args()
ids = [l.strip() for l in open(os.path.join(args.data, "ImageSets/Main/train.txt")) if l.strip()]

# 1) k-means is the slow part, so run it once per image and keep the labels
cache = []
gt_areas = []
for i in ids:
    img = cv2.imread(os.path.join(args.data, "JPEGImages", i + ".jpg"))
    gt = cells.read_boxes(os.path.join(args.data, "Annotations", i + ".xml"))
    cache.append((cells.kmeans_labels(img, cells.PARAMS["blur"]), gt))
    gt_areas += [(b[2] - b[0]) * (b[3] - b[1]) for b in gt["RBC"]]

# a round cell fills about pi/4 of its box -> a first guess for one cell's area
print("median RBC box area:", np.median(gt_areas), " -> disk area guess:", int(np.median(gt_areas) * np.pi / 4))

# 2) grid search for the RBC area rule (lowest mean absolute error on train)
best = None
for single, min_area in itertools.product(range(4000, 20001, 500), [300, 600, 1000, 1500, 2000, 3000]):
    p = dict(cells.PARAMS, rbc_single_area=single, rbc_min_area=min_area)
    errs = []
    for labels, gt in cache:
        wbc_boxes, _ = cells.detect_wbc(labels, p)
        n, _, _ = cells.count_rbc(labels, wbc_boxes, p)
        errs.append(abs(n - len(gt["RBC"])))
    mae = np.mean(errs)
    if best is None or mae < best[0]:
        best = (mae, single, min_area)
print("best RBC: MAE=%.2f single_area=%d min_area=%d" % best)

# 3) grid search for WBC (lowest count error, then highest IoU)
best_w = None
for min_area, merge, pad in itertools.product([800, 1500, 2500, 3500, 5000], [9, 15, 25], [10, 20, 30, 40]):
    p = dict(cells.PARAMS, wbc_min_area=min_area, wbc_merge=merge, wbc_pad=pad)
    errs, ious = [], []
    for labels, gt in cache:
        boxes, _ = cells.detect_wbc(labels, p)
        errs.append(abs(len(boxes) - len(gt["WBC"])))
        ious += cells.match_boxes(boxes, gt["WBC"])
    score = (np.mean(errs), -np.mean(ious))
    if best_w is None or score < best_w[0]:
        best_w = (score, min_area, merge, pad)
(mae_w, neg_iou), min_area, merge, pad = best_w
print("best WBC: MAE=%.3f IoU=%.3f min_area=%d merge=%d pad=%d" % (mae_w, -neg_iou, min_area, merge, pad))
