"""
run.py - Run the cell counter on BCCD images and write all results.
Usage: python src/run.py --data BCCD_Dataset/BCCD --split test --out results
Outputs (in --out):
  per_image_<split>.csv   counts for every image
  summary.csv             MAE / IoU table for each split
  overlays/               example images with boxes drawn
  figures/                plots (predicted vs true counts, error histograms)
"""
import argparse, os, sys, csv
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")                       # draw plots without a screen
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import cells

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="BCCD_Dataset/BCCD", help="folder with JPEGImages, Annotations, ImageSets")
ap.add_argument("--out", default="results")
ap.add_argument("--n_overlays", type=int, default=8, help="how many example overlays per split")
args = ap.parse_args()
os.makedirs(os.path.join(args.out, "overlays"), exist_ok=True)
os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)


def draw_overlay(img, gt, res):
    """Green = true WBC box, blue = predicted WBC box, yellow = true RBC box,
    red outline = detected RBC regions, number = cells counted in that blob."""
    vis = img.copy()
    contours, _ = cv2.findContours(res["rbc_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 0, 255), 2)
    for (x, y, w, h, n) in res["rbc_blobs"]:
        cv2.putText(vis, str(n), (x + w // 2 - 6, y + h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for b in gt["RBC"]:
        cv2.rectangle(vis, b[:2], b[2:], (0, 220, 255), 1)
    for b in gt["WBC"]:
        cv2.rectangle(vis, b[:2], b[2:], (0, 200, 0), 3)
    for b in res["wbc_boxes"]:
        cv2.rectangle(vis, b[:2], b[2:], (255, 0, 0), 2)
    text = "RBC pred %d / true %d   WBC pred %d / true %d" % (
        res["rbc_count"], len(gt["RBC"]), res["wbc_count"], len(gt["WBC"]))
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(vis, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return vis


summary = []
train_mean = None          # mean RBC count of the train split (used as a simple baseline)
for split in ["train", "val", "test"]:
    ids = [l.strip() for l in open(os.path.join(args.data, "ImageSets/Main", split + ".txt")) if l.strip()]
    rows, ious = [], []
    for k, i in enumerate(ids):
        img = cv2.imread(os.path.join(args.data, "JPEGImages", i + ".jpg"))
        gt = cells.read_boxes(os.path.join(args.data, "Annotations", i + ".xml"))
        res = cells.process_image(img)
        img_ious = cells.match_boxes(res["wbc_boxes"], gt["WBC"])
        ious += img_ious
        rows.append([i, res["rbc_count"], len(gt["RBC"]), res["wbc_count"], len(gt["WBC"]),
                     round(float(np.mean(img_ious)), 3) if img_ious else ""])
        if split == "test" and k < args.n_overlays:          # save a few examples
            cv2.imwrite(os.path.join(args.out, "overlays", i + ".jpg"), draw_overlay(img, gt, res))

    with open(os.path.join(args.out, "per_image_%s.csv" % split), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "rbc_pred", "rbc_true", "wbc_pred", "wbc_true", "wbc_mean_iou"])
        w.writerows(rows)

    rp = np.array([r[1] for r in rows]); rt = np.array([r[2] for r in rows])
    wp = np.array([r[3] for r in rows]); wt = np.array([r[4] for r in rows])
    ious = np.array(ious)
    if split == "train":
        train_mean = int(round(rt.mean()))
    summary.append({
        "split": split, "images": len(rows),
        "rbc_true_mean": float(round(rt.mean(), 2)), "rbc_pred_mean": float(round(rp.mean(), 2)),
        "rbc_MAE": float(round(np.abs(rp - rt).mean(), 2)),
        "rbc_baseline_MAE": float(round(np.abs(train_mean - rt).mean(), 2)),
        "rbc_corr": float(round(np.corrcoef(rp, rt)[0, 1], 2)),
        "rbc_rel_error_%": float(round(100 * np.abs(rp - rt).sum() / rt.sum(), 1)),
        "wbc_MAE": float(round(np.abs(wp - wt).mean(), 3)),
        "wbc_exact_%": float(round(100 * (wp == wt).mean(), 1)),
        "wbc_mean_IoU": float(round(ious.mean(), 3)),
        "wbc_IoU>=0.5_%": float(round(100 * (ious >= 0.5).mean(), 1)),
    })

    if split == "test":                                        # figures for the test split
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        m = max(rt.max(), rp.max()) + 2
        ax[0].scatter(rt, rp, s=18, alpha=0.7)
        ax[0].plot([0, m], [0, m], "k--", lw=1)
        ax[0].set_xlabel("annotated RBC boxes"); ax[0].set_ylabel("predicted RBC count")
        ax[0].set_title("RBC count (test)")
        ax[1].hist(ious, bins=np.linspace(0, 1, 11), color="tab:purple", edgecolor="white")
        ax[1].set_xlabel("IoU with true WBC box"); ax[1].set_ylabel("number of WBCs")
        ax[1].set_title("WBC box IoU (test)")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "figures", "test_rbc_scatter_wbc_iou.png"), dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.hist(rp - rt, bins=range(int((rp - rt).min()) - 1, int((rp - rt).max()) + 2), color="tab:red", edgecolor="white")
        ax.set_xlabel("RBC error (pred - true)"); ax.set_ylabel("images"); ax.set_title("RBC count error (test)")
        fig.tight_layout(); fig.savefig(os.path.join(args.out, "figures", "test_rbc_error_hist.png"), dpi=150)
        plt.close(fig)

with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader(); w.writerows(summary)
for s in summary:
    print(s)
