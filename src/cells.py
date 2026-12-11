"""
cells.py - Core functions for counting blood cells (RBC and WBC)
COM404 - CV-039 - Counting blood cells by segmentation
Author: Laith Faeq Khalil Ahmed Al-Marsoumi
Method: k-means colour clustering in HSV + connected components + area rules.
"""
import xml.etree.ElementTree as ET   # to read the XML annotation files
import cv2                           # OpenCV: image processing
import numpy as np                   # arrays and maths

# ----------------------------------------------------------------------
# Parameters (chosen on the TRAIN split only, see tune.py)
# ----------------------------------------------------------------------
PARAMS = {
    "blur": 5,              # size of Gaussian blur kernel (removes noise)
    "wbc_min_area": 3500,   # smallest nucleus blob (pixels) accepted as a WBC
    "wbc_merge": 25,        # closing size that joins the lobes of one nucleus
    "wbc_pad": 20,          # pixels added around the nucleus box to cover the whole cell
    "rbc_min_area": 3000,   # smaller blobs are noise / platelets
    "rbc_single_area": 12000 # typical area of ONE red cell (pixels)
}


def read_boxes(xml_path):
    """Read the ground-truth boxes from one BCCD XML file.
    Returns a dict: {'RBC': [(x1,y1,x2,y2),...], 'WBC': [...], 'Platelets': [...]}"""
    boxes = {"RBC": [], "WBC": [], "Platelets": []}
    root = ET.parse(xml_path).getroot()
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        b = obj.find("bndbox")
        box = tuple(int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.setdefault(name, []).append(box)
    return boxes


def kmeans_labels(img_bgr, blur):
    """Cluster every pixel into 3 groups using its Saturation and Value (HSV).
    Group 0 = background (lowest S), 1 = red cells, 2 = WBC nucleus (highest S)."""
    smooth = cv2.GaussianBlur(img_bgr, (blur, blur), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    data = hsv[:, :, 1:].reshape(-1, 2).astype(np.float32)        # columns: S, V
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)                                              # same result every run
    _, labels, centers = cv2.kmeans(data, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(centers[:, 0])          # sort clusters by saturation
    rank = np.zeros(3, dtype=int)
    rank[order] = [0, 1, 2]                    # rename clusters to 0,1,2
    return rank[labels.ravel()].reshape(hsv.shape[:2])


def fill_holes(mask):
    """Fill the pale centre of red cells (holes inside a white blob)."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # black frame
    h, w = padded.shape
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)   # paint the outside background white
    holes = cv2.bitwise_not(padded)[1:-1, 1:-1]   # what was NOT reached = holes
    return cv2.bitwise_or(mask, holes)


def detect_wbc(labels, p):
    """Find white blood cells from the nucleus cluster (label 2).
    Returns list of boxes (x1,y1,x2,y2) and the nucleus mask."""
    nucleus = np.uint8(labels == 2) * 255
    nucleus = cv2.morphologyEx(nucleus, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # remove dots
    k = np.ones((p["wbc_merge"], p["wbc_merge"]), np.uint8)
    nucleus = cv2.morphologyEx(nucleus, cv2.MORPH_CLOSE, k)       # join the lobes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(nucleus)
    h, w = labels.shape
    boxes = []
    keep = np.zeros_like(nucleus)
    for i in range(1, n):                                       # 0 is the background
        x, y, bw, bh, area = stats[i]
        if area < p["wbc_min_area"]:
            continue
        pad = p["wbc_pad"]
        boxes.append((max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)))
        keep[lab == i] = 255
    return boxes, keep


def count_rbc(labels, wbc_boxes, p):
    """Count red cells from the RBC cluster (label 1) with an area rule.
    A blob of area A counts as round(A / single_cell_area) cells (at least 1)."""
    mask = np.uint8(labels == 1) * 255
    for (x1, y1, x2, y2) in wbc_boxes:          # WBC cytoplasm is not a red cell
        mask[y1:y2, x1:x2] = 0
    mask = fill_holes(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))   # cut thin bridges
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    total = 0
    blobs = []                                  # (x, y, w, h, cells_in_blob)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < p["rbc_min_area"]:
            continue
        cells = max(1, int(round(area / p["rbc_single_area"])))   # split touching cells
        total += cells
        blobs.append((x, y, bw, bh, cells))
    return total, blobs, mask


def process_image(img_bgr, p=PARAMS):
    """Full pipeline for one image. Returns a dict with counts, boxes and masks."""
    labels = kmeans_labels(img_bgr, p["blur"])
    wbc_boxes, nucleus = detect_wbc(labels, p)
    rbc_count, rbc_blobs, rbc_mask = count_rbc(labels, wbc_boxes, p)
    return {"wbc_boxes": wbc_boxes, "wbc_count": len(wbc_boxes),
            "rbc_count": rbc_count, "rbc_blobs": rbc_blobs,
            "rbc_mask": rbc_mask, "nucleus": nucleus}


def iou(a, b):
    """Intersection over Union of two boxes (x1,y1,x2,y2)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pred, gt):
    """Greedy matching: each ground-truth box takes the free predicted box
    with the highest IoU. Returns a list of IoU values (0 if not matched)."""
    used = set()
    result = []
    for g in gt:
        best, best_j = 0.0, -1
        for j, q in enumerate(pred):
            if j not in used and iou(g, q) > best:
                best, best_j = iou(g, q), j
        if best_j >= 0:
            used.add(best_j)
        result.append(best)
    return result
