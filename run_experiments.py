"""Team 6 - Controlled Ablation & Parameter Selection STRICTLY on Tuning Cameras (2, 3, 4, 5, 8, 9).

NEVER reads test_list.txt or cameras 1, 6, 7 during parameter selection!
Evaluates:
  1. Standalone Classical CV methods (Rule-based Edge+Gradient+Color, and LBP+Sobel+HSV kNN via Leave-One-Camera-Out).
  2. Improvement A (YOLO11n inference settings: imgsz, conf, iou, classes).
  3. Improvement B (Geometry: Lower-body Overlap Ratio + 1-to-1 Hungarian Matching vs naive overlap vs centre).
  4. Improvement C (Classical CV: CLAHE illumination enhancement, and Classical Slot-Crop Verifier for missed cars).
  5. Combined incremental pipeline on tuning_list.txt and hard_list.txt, with exact CPU FPS.
"""

import csv
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.feature import local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from ultralytics import YOLO

from make_gt import parse_image_key

DATA_ROOT = "data/CNRPark-EXT"


def load_slots(root: str, cam: int):
    sx, sy = 1000.0 / 2592.0, 750.0 / 1944.0
    slots = []
    with open(os.path.join(root, f"camera{cam}.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            slots.append((
                int(r["SlotId"]),
                float(r["X"]) * sx,
                float(r["Y"]) * sy,
                float(r["W"]) * sx,
                float(r["H"]) * sy,
            ))
    return slots


def load_gt_csv(path: str):
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["item"]: int(r["true"]) for r in csv.DictReader(fh)}


def load_slot_labels(root: str):
    labels = defaultdict(dict)
    with open(os.path.join(root, "CNRPark+EXT.csv"), newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cam = r["camera"].strip()
            if not cam.isdigit():
                continue
            labels[(cam.zfill(2), r["datetime"].strip())][int(r["slot_id"])] = int(r["occupancy"])
    return labels


def compute_score(gt_map, pred_map):
    by_cam = defaultdict(lambda: [0, 0, 0])
    for k, t in gt_map.items():
        cam = k.split("_")[0]
        by_cam[cam][0] += 1
        by_cam[cam][1] += t
        by_cam[cam][2] += abs(pred_map[k] - t)
    T = sum(v[1] for v in by_cam.values())
    E = sum(v[2] for v in by_cam.values())
    per_cam = {c: round(100.0 * v[2] / v[1], 1) for c, v in sorted(by_cam.items())}
    return 100.0 * E / T, E, T, per_cam


def apply_clahe_lab(img, clip_limit=2.0, grid=(8, 8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def extract_classical_slot_features(img, slots):
    """Pure classical CV features per slot (no deep learning):
    - Inner-crop Sobel gradient magnitude (mean, p75, std)
    - Canny edge density (overall & center region)
    - Laplacian variance (focus/detail energy)
    - LAB luminance contrast & chroma std (cars have distinct color/specular highlights vs flat asphalt)
    - Uniform LBP histogram (32x32 resized crop, 10 bins)
    """
    H, W = img.shape[:2]
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab_full = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    # Precompute Sobel & Canny once per image (very fast on CPU!)
    blur_full = cv2.GaussianBlur(gray_full, (3, 3), 0)
    gx = cv2.Sobel(blur_full, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_full, cv2.CV_32F, 0, 1, ksize=3)
    mag_full = cv2.magnitude(gx, gy)
    edges_full = cv2.Canny(blur_full, 50, 140)

    feats = []
    for _, x, y, w, h in slots:
        # Use central 80% of slot to reduce neighbor border contamination
        mx, my = w * 0.10, h * 0.10
        x1 = max(0, int(x + mx))
        y1 = max(0, int(y + my))
        x2 = min(W, int(x + w - mx))
        y2 = min(H, int(y + h - my))
        if x2 - x1 < 4 or y2 - y1 < 4:
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(W, int(x + w)), min(H, int(y + h))

        g_crop = gray_full[y1:y2, x1:x2]
        m_crop = mag_full[y1:y2, x1:x2]
        e_crop = edges_full[y1:y2, x1:x2]
        lab_crop = lab_full[y1:y2, x1:x2]

        # Resize to fixed 32x32 for scale-invariant texture
        g32 = cv2.resize(g_crop, (32, 32), interpolation=cv2.INTER_AREA)
        # Local contrast normalized (illumination invariant)
        g32_norm = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g32)
        lbp = local_binary_pattern(g32_norm, P=8, R=1, method="uniform").astype(np.uint8)
        lbp_hist = np.bincount(lbp.ravel(), minlength=10).astype(np.float32)
        lbp_hist = np.sqrt(lbp_hist / max(1.0, lbp_hist.sum()))

        # Sobel on fixed 32x32 for scale-invariance across distant/near cameras!
        gx32 = cv2.Sobel(g32_norm, cv2.CV_32F, 1, 0, ksize=3)
        gy32 = cv2.Sobel(g32_norm, cv2.CV_32F, 0, 1, ksize=3)
        mag32 = cv2.magnitude(gx32, gy32)
        edges32 = cv2.Canny(g32_norm, 60, 150)
        lap32 = cv2.Laplacian(g32_norm, cv2.CV_32F)

        # Center 16x16 vs border of 32x32
        c_mag = float(mag32[8:24, 8:24].mean())
        c_edge = float((edges32[8:24, 8:24] > 0).mean())
        edge_dens = float((edges32 > 0).mean())
        edge_raw = float((e_crop > 0).mean())
        mag_mean = float(mag32.mean())
        mag_std = float(mag32.std())
        mag_p80 = float(np.percentile(mag32, 80))
        lap_var = float(lap32.var())
        g_std = float(g_crop.std())
        g_iqr = float(np.percentile(g_crop, 90) - np.percentile(g_crop, 10))
        a_std = float(lab_crop[:, :, 1].std())
        b_std = float(lab_crop[:, :, 2].std())
        chroma_dist = float(np.sqrt((lab_crop[:, :, 1].astype(np.float32) - 128.0) ** 2 +
                                    (lab_crop[:, :, 2].astype(np.float32) - 128.0) ** 2).mean())

        vec = np.concatenate([
            np.array([
                edge_dens, c_edge, edge_raw,
                mag_mean / 100.0, c_mag / 100.0, mag_std / 100.0, mag_p80 / 100.0,
                np.log1p(lap_var) / 10.0,
                g_std / 50.0, g_iqr / 100.0,
                a_std / 20.0, b_std / 20.0, chroma_dist / 30.0,
            ], dtype=np.float32),
            lbp_hist,
        ])
        feats.append(vec)
    return np.asarray(feats, dtype=np.float32)


def centre_match(slots, boxes):
    if len(boxes) == 0:
        return np.zeros(len(slots), dtype=int)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    occ = np.zeros(len(slots), dtype=int)
    for i, (_, x, y, w, h) in enumerate(slots):
        if np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)):
            occ[i] = 1
    return occ


def overlap_match(slots, boxes, conf_thresh=0.25, overlap_thresh=0.20, top_crop=0.25, one_to_one=True, metric="gmean"):
    """Match detected vehicles to parking slots using lower-body footprint overlap."""
    if len(boxes) == 0:
        return np.zeros(len(slots), dtype=int)
    keep = boxes[:, 4] >= conf_thresh
    boxes = boxes[keep]
    if len(boxes) == 0:
        return np.zeros(len(slots), dtype=int)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1] + (boxes[:, 3] - boxes[:, 1]) * top_crop
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    b_area = np.maximum(1.0, (x2 - x1) * (y2 - y1))

    scores = np.zeros((len(slots), len(boxes)), dtype=np.float32)
    for i, (_, sx, sy, sw, sh) in enumerate(slots):
        s_area = max(1.0, sw * sh)
        ix1 = np.maximum(sx, x1)
        iy1 = np.maximum(sy, y1)
        ix2 = np.minimum(sx + sw, x2)
        iy2 = np.minimum(sy + sh, y2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        if metric == "gmean":
            sc = inter / np.sqrt(s_area * b_area)
        elif metric == "ios":
            sc = inter / s_area
        elif metric == "iou":
            sc = inter / (s_area + b_area - inter + 1e-6)
        else:
            sc = inter / np.minimum(s_area, b_area)
        scores[i] = np.where(sc >= overlap_thresh, sc, 0.0)

    if one_to_one:
        r_idx, c_idx = linear_sum_assignment(scores, maximize=True)
        occ = np.zeros(len(slots), dtype=int)
        for r, c in zip(r_idx, c_idx):
            if scores[r, c] > 0:
                occ[r] = 1
        return occ
    else:
        return (scores.max(axis=1) > 0).astype(int)


def main():
    with open("tuning_list.txt", encoding="utf-8") as fh:
        tuning_paths = [l.strip() for l in fh if l.strip()]
    gt_tuning = load_gt_csv("gt_tuning.csv")
    gt_hard = load_gt_csv("gt_hard.csv")
    slot_labels = load_slot_labels(DATA_ROOT)

    # Preload images & slots for tuning set (305 images ~ fast in RAM!)
    print("Loading 305 tuning images...")
    imgs = []
    slots_cache = {}
    items = []
    cams = []
    slot_gt_list = []
    for rel_path in tuning_paths:
        item, csv_cam, csv_dt = parse_image_key(rel_path)
        cam = int(csv_cam)
        if cam not in slots_cache:
            slots_cache[cam] = load_slots(DATA_ROOT, cam)
        img = cv2.imread(os.path.join(DATA_ROOT, rel_path))
        imgs.append(img)
        items.append(item)
        cams.append(cam)
        slot_gt_list.append(slot_labels[(csv_cam, csv_dt)])

    # =========================================================================
    # 1. STANDALONE CLASSICAL CV (NO DEEP LEARNING)
    # =========================================================================
    print("\n=== 1. STANDALONE CLASSICAL CV METHODS (Tuning Set) ===")
    t0 = time.perf_counter()
    all_feats = [extract_classical_slot_features(im, slots_cache[c]) for im, c in zip(imgs, cams)]
    t_feat = time.perf_counter() - t0
    feat_fps = len(imgs) / t_feat
    print(f"Classical feature extraction speed: {1000*t_feat/len(imgs):.1f} ms/img ({feat_fps:.1f} FPS)")

    # 1a. Pure rule-based classical (NO ML training at all! Sobel gradient + Canny edge threshold)
    best_rule = (999.0, None)
    for w_edge in [0.3, 0.5, 0.7]:
        for thresh in np.linspace(0.25, 0.75, 26):
            preds = {}
            for item, feat in zip(items, all_feats):
                # score combines Canny edge density (feat[:,0]) and normalized Sobel mag (feat[:,3])
                sc = w_edge * feat[:, 0] + (1 - w_edge) * feat[:, 3]
                free = int((sc < thresh).sum())
                preds[item] = free
            err, E, T, per_cam = compute_score(gt_tuning, preds)
            if err < best_rule[0]:
                best_rule = (err, (w_edge, round(float(thresh), 3), per_cam))
    print(f"Pure Rule-Based Classical (Canny+Sobel threshold): err={best_rule[0]:.1f}% params={best_rule[1]}")

    # 1b. Leave-One-Camera-Out Classical Features + LogisticRegression & kNN (cross-camera unseen test!)
    X_by_cam, y_by_cam = defaultdict(list), defaultdict(list)
    for cam, feat, slots, gt_map in zip(cams, all_feats, [slots_cache[c] for c in cams], slot_gt_list):
        for i, (sid, *_) in enumerate(slots):
            if sid in gt_map:
                X_by_cam[cam].append(feat[i])
                y_by_cam[cam].append(gt_map[sid])

    for clf_name, make_clf in [
        ("Classical_LogReg_LOCO", lambda: LogisticRegression(C=0.5, max_iter=500)),
        ("Classical_kNN7_LOCO", lambda: KNeighborsClassifier(n_neighbors=7, weights="distance")),
    ]:
        preds = {}
        t0 = time.perf_counter()
        models = {}
        for hold_cam in sorted(X_by_cam):
            X_tr = np.vstack([X_by_cam[c] for c in X_by_cam if c != hold_cam])
            y_tr = np.concatenate([y_by_cam[c] for c in y_by_cam if c != hold_cam])
            scaler = StandardScaler().fit(X_tr)
            clf = make_clf().fit(scaler.transform(X_tr), y_tr)
            models[hold_cam] = (scaler, clf)
        t_inf0 = time.perf_counter()
        for item, cam, feat in zip(items, cams, all_feats):
            scaler, clf = models[cam]
            p = clf.predict(scaler.transform(feat))
            preds[item] = int((p == 0).sum())
        t_inf = time.perf_counter() - t_inf0
        err, E, T, per_cam = compute_score(gt_tuning, preds)
        hard_err, _, _, _ = compute_score(gt_hard, preds)
        total_fps = len(imgs) / (t_feat + t_inf)
        print(f"{clf_name:24s}: tuning_err={err:5.1f}% | hard_err={hard_err:5.1f}% | FPS={total_fps:5.1f} | per_cam={per_cam}")

    # =========================================================================
    # 2. YOLO11n CACHE RAW DETECTIONS AT DIFFERENT IMGSZ (to fast-ablate!)
    # =========================================================================
    model = YOLO("yolo11n.pt")
    cache = {}
    fps_map = {}

    for label, imgsz, use_clahe, classes in [
        ("raw_640_v3", 640, False, [2, 5, 7]),
        ("raw_960_v4", 960, False, [2, 3, 5, 7]),
        ("raw_1024_v4", 1024, False, [2, 3, 5, 7]),
        ("raw_1280_v4", 1280, False, [2, 3, 5, 7]),
        ("clahe_640_v3", 640, True, [2, 5, 7]),
        ("clahe_1280_v4", 1280, True, [2, 3, 5, 7]),
    ]:
        # warmup
        _ = model.predict(imgs[0], imgsz=imgsz, conf=0.03, iou=0.60, classes=classes, device="cpu", verbose=False)
        t0 = time.perf_counter()
        boxes_list = []
        for im in imgs:
            inp = apply_clahe_lab(im) if use_clahe else im
            res = model.predict(inp, imgsz=imgsz, conf=0.03, iou=0.60, classes=classes, device="cpu", verbose=False)[0]
            boxes_list.append(res.boxes.data.cpu().numpy())
        dt = time.perf_counter() - t0
        cache[label] = boxes_list
        fps_map[label] = len(imgs) / dt
        print(f"\nCached {label:16s}: {1000*dt/len(imgs):5.1f} ms/img ({fps_map[label]:4.1f} FPS)")

    # =========================================================================
    # 3. ABLATION A: YOLO SETTINGS (imgsz + conf) with BASELINE CENTRE RULE
    # =========================================================================
    print("\n=== 2. ABLATION A: YOLO SETTINGS (Baseline Centre Rule) ===")
    for label in ["raw_640_v3", "clahe_640_v3", "raw_960_v4", "raw_1024_v4", "raw_1280_v4", "clahe_1280_v4"]:
        for conf in [0.25, 0.15, 0.10, 0.08, 0.06, 0.04]:
            preds = {}
            for item, cam, boxes in zip(items, cams, cache[label]):
                b = boxes[boxes[:, 4] >= conf] if len(boxes) else boxes
                occ = centre_match(slots_cache[cam], b)
                preds[item] = int((occ == 0).sum())
            err, _, _, per_cam = compute_score(gt_tuning, preds)
            hard_err, _, _, _ = compute_score(gt_hard, preds)
            if conf in (0.25, 0.10, 0.06, 0.04):
                print(f"  {label:14s} conf={conf:.2f} | tuning={err:5.1f}% | hard={hard_err:5.1f}% | FPS={fps_map[label]:4.1f} | {per_cam}")

    # =========================================================================
    # 4. ABLATION B: GEOMETRY MATCHING (Lower-Body Overlap + 1-to-1 Hungarian)
    # =========================================================================
    print("\n=== 3. ABLATION B: GEOMETRY MATCHING ON BASELINE (640, conf=0.25) & TUNED (1280) ===")
    # First test geometry ALONE on baseline 640 conf=0.25
    for metric in ["gmean", "ios"]:
        for top_crop in [0.0, 0.25, 0.32]:
            for ov in [0.15, 0.20, 0.25, 0.30]:
                for one2one in [False, True]:
                    preds = {}
                    for item, cam, boxes in zip(items, cams, cache["raw_640_v3"]):
                        occ = overlap_match(slots_cache[cam], boxes, conf_thresh=0.25,
                                            overlap_thresh=ov, top_crop=top_crop, one_to_one=one2one, metric=metric)
                        preds[item] = int((occ == 0).sum())
                    err, _, _, _ = compute_score(gt_tuning, preds)
                    if err <= 14.5:
                        print(f"  [640@0.25] {metric:5s} crop={top_crop:.2f} ov={ov:.2f} 1to1={str(one2one):5s} -> tuning={err:5.1f}%")

    # Now grid search geometry on tuned 1024 and 1280 (strictly on tuning_list!)
    best_geom = {}
    for label in ["raw_960_v4", "raw_1024_v4", "raw_1280_v4", "clahe_1280_v4"]:
        best = (999.0, None)
        for conf in [0.04, 0.06, 0.08, 0.10, 0.12]:
            for metric in ["gmean", "ios"]:
                for top_crop in [0.0, 0.20, 0.30]:
                    for ov in [0.16, 0.20, 0.24, 0.28, 0.32]:
                        for one2one in [True, False]:
                            preds = {}
                            for item, cam, boxes in zip(items, cams, cache[label]):
                                occ = overlap_match(slots_cache[cam], boxes, conf_thresh=conf,
                                                    overlap_thresh=ov, top_crop=top_crop, one_to_one=one2one, metric=metric)
                                preds[item] = int((occ == 0).sum())
                            err, _, _, per_cam = compute_score(gt_tuning, preds)
                            if err < best[0]:
                                hard_err, _, _, _ = compute_score(gt_hard, preds)
                                best = (err, (conf, metric, top_crop, ov, one2one, hard_err, per_cam))
        best_geom[label] = best
        print(f"BEST {label:14s}: tuning={best[0]:.2f}% | hard={best[1][5]:.2f}% | params={best[1][:5]} | FPS={fps_map[label]:.1f} | {best[1][6]}")

    # =========================================================================
    # 5. ABLATION C: HYBRID CLASSICAL VERIFIER FOR MISSED CARS (LOCO-CV ON TUNING!)
    # =========================================================================
    print("\n=== 4. ABLATION C: HYBRID YOLO + CLASSICAL VERIFIER (LOCO-CV on Tuning Cameras) ===")
    # Use LOCO LogisticRegression probabilities (trained ONLY on other tuning cameras!)
    loco_probs = []
    loco_models = {}
    for hold_cam in sorted(X_by_cam):
        X_tr = np.vstack([X_by_cam[c] for c in X_by_cam if c != hold_cam])
        y_tr = np.concatenate([y_by_cam[c] for c in y_by_cam if c != hold_cam])
        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=0.5, max_iter=500).fit(scaler.transform(X_tr), y_tr)
        loco_models[hold_cam] = (scaler, clf)
    for cam, feat in zip(cams, all_feats):
        scaler, clf = loco_models[cam]
        loco_probs.append(clf.predict_proba(scaler.transform(feat))[:, 1])

    for label in ["raw_1024_v4", "raw_1280_v4"]:
        conf, metric, top_crop, ov, one2one, _, _ = best_geom[label][1]
        best_hyb = (999.0, None)
        for p_hi in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
            for p_lo in [0.0, 0.05, 0.10, 0.15]:
                preds = {}
                for item, cam, boxes, probs in zip(items, cams, cache[label], loco_probs):
                    occ = overlap_match(slots_cache[cam], boxes, conf_thresh=conf,
                                        overlap_thresh=ov, top_crop=top_crop, one_to_one=one2one, metric=metric)
                    # Classical rescues missed cars (high classical occupied prob)
                    # and rejects obvious empty-asphalt false positives (very low classical prob)
                    occ_h = occ.copy()
                    occ_h[(occ == 0) & (probs >= p_hi)] = 1
                    if p_lo > 0:
                        occ_h[(occ == 1) & (probs <= p_lo)] = 0
                    preds[item] = int((occ_h == 0).sum())
                err, _, _, per_cam = compute_score(gt_tuning, preds)
                if err < best_hyb[0]:
                    hard_err, _, _, _ = compute_score(gt_hard, preds)
                    best_hyb = (err, (p_hi, p_lo, hard_err, per_cam))
        print(f"HYBRID {label:12s}: tuning={best_hyb[0]:.2f}% | hard={best_hyb[1][2]:.2f}% | p_hi={best_hyb[1][0]} p_lo={best_hyb[1][1]} | {best_hyb[1][3]}")

    # Also test pure rule-based classical rescue (zero ML training!)
    for label in ["raw_1024_v4", "raw_1280_v4"]:
        conf, metric, top_crop, ov, one2one, _, _ = best_geom[label][1]
        best_rhyb = (999.0, None)
        for edge_th in [0.20, 0.25, 0.30, 0.35]:
            for mag_th in [0.40, 0.50, 0.60, 0.70]:
                preds = {}
                for item, cam, boxes, feat in zip(items, cams, cache[label], all_feats):
                    occ = overlap_match(slots_cache[cam], boxes, conf_thresh=conf,
                                        overlap_thresh=ov, top_crop=top_crop, one_to_one=one2one, metric=metric)
                    # feat[:, 0] = Canny edge density, feat[:, 3] = Sobel mag/100
                    rescue = (occ == 0) & (feat[:, 0] >= edge_th) & (feat[:, 3] >= mag_th)
                    occ_h = occ.copy()
                    occ_h[rescue] = 1
                    preds[item] = int((occ_h == 0).sum())
                err, _, _, per_cam = compute_score(gt_tuning, preds)
                if err < best_rhyb[0]:
                    hard_err, _, _, _ = compute_score(gt_hard, preds)
                    best_rhyb = (err, (edge_th, mag_th, hard_err, per_cam))
        print(f"PURE-CLASSICAL-RESCUE {label:12s}: tuning={best_rhyb[0]:.2f}% | hard={best_rhyb[1][2]:.2f}% | edge>={best_rhyb[1][0]} mag>={best_rhyb[1][1]} | {best_rhyb[1][3]}")


if __name__ == "__main__":
    main()
