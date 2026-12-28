"""Team 6 - Unified Parking Occupancy Detection System (Single Source of Truth).

Used identically by:
  - run_system.py   (batch CLI evaluation for tuning, test, and Demo Day hidden test sets)
  - app.py          (Gradio interactive web app for live/image/video demos)
  - eval_ablation.py (reproducible experiment table & experiment_log.csv generation)

NEVER reads any ground-truth label file (CNRPark+EXT.csv) at runtime.
Only requires an input image and slot geometry (cameraN.csv or JSON polygons).

Locked Configuration (selected strictly on tuning cameras 2, 3, 4, 5, 8, 9):
  - Base detector: yolo11n.pt (same model family/size as official baseline)
  - Improvement 1 (YOLO Settings): imgsz=1024, conf=0.04, iou=0.60, classes=[2, 3, 5, 7]
  - Improvement 2 (Geometry Matching): Lower-80% vehicle box (top_crop=0.20) +
        geometric-mean overlap >= 0.28 + 1-to-1 Hungarian assignment (linear_sum_assignment)
  - Improvement 3 (Classical CV — LAB-CLAHE): clipLimit=2.0, tileGridSize=(8, 8) on L-channel
  - Improvement 4 (Classical CV — Texture Verifier): Canny + Sobel + Uniform LBP + LAB features
        trained strictly on tuning cameras (2, 3, 4, 5, 8, 9) to filter ultra-low-confidence
        YOLO matches (0.04 <= conf < 0.12) when classical occupied prob < 0.05.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.feature import local_binary_pattern
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YOLO_WEIGHTS = str(ROOT / "yolo11n.pt")
DEFAULT_CLASSICAL_MODEL = ROOT / "models" / "classical_slot_clf.joblib"

# Original CNRPark+EXT full image size for cameraN.csv coordinates
CNR_ORIG_W = 2592.0
CNR_ORIG_H = 1944.0

# Vehicle COCO class IDs: car (2), motorcycle (3), bus (5), truck (7)
BASELINE_CLASSES = [2, 5, 7]
TUNED_CLASSES = [2, 3, 5, 7]

# Locked hyperparameters (strictly selected on tuning_list.txt cameras 2, 3, 4, 5, 8, 9)
LOCKED_IMGSZ = 1024
LOCKED_CONF = 0.04
LOCKED_IOU = 0.60
LOCKED_TOP_CROP = 0.20
LOCKED_OVERLAP = 0.28
LOCKED_CLAHE_CLIP = 2.0
LOCKED_CLAHE_GRID = (8, 8)
LOCKED_LOW_CONF_UPPER = 0.12
LOCKED_CLASSICAL_REJECT_PROB = 0.05


@dataclass(frozen=True)
class Slot:
    """Single parking slot represented by axis-aligned box (x, y, w, h) in image pixel coords."""
    slot_id: int
    x: float
    y: float
    w: float
    h: float


def load_slots_from_csv(csv_path: str | Path, img_w: int = 1000, img_h: int = 750) -> List[Slot]:
    """Load slots from CNRPark+EXT cameraN.csv and scale from 2592x1944 to (img_w, img_h)."""
    sx = img_w / CNR_ORIG_W
    sy = img_h / CNR_ORIG_H
    slots: List[Slot] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            slots.append(Slot(
                slot_id=int(row["SlotId"]),
                x=float(row["X"]) * sx,
                y=float(row["Y"]) * sy,
                w=float(row["W"]) * sx,
                h=float(row["H"]) * sy,
            ))
    return slots


def load_slots_from_json(json_path: str | Path) -> List[Slot]:
    """Load slots from Ultralytics-style JSON ([{'id': ..., 'points': [[x,y], ...]}])."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("JSON file must contain a non-empty list of parking slot regions.")
    slots: List[Slot] = []
    for idx, region in enumerate(data, 1):
        pts = np.asarray(region["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError(f"Invalid polygon coordinates in slot #{idx}.")
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        sid = int(region.get("id", idx)) if str(region.get("id", idx)).isdigit() else idx
        slots.append(Slot(slot_id=sid, x=x1, y=y1, w=max(1.0, x2 - x1), h=max(1.0, y2 - y1)))
    return slots


def apply_clahe_lab(image_bgr: np.ndarray, clip_limit: float = LOCKED_CLAHE_CLIP,
                    tile_grid: Tuple[int, int] = LOCKED_CLAHE_GRID) -> np.ndarray:
    """Classical CV illumination normalization: CLAHE on L-channel in CIE-LAB color space."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def extract_classical_slot_features(
    image_bgr: np.ndarray,
    slots: Sequence[Slot],
    indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Extract 23-dim classical CV features per slot (Sobel, Canny, Laplacian, LAB contrast, Uniform LBP).

    If `indices` is given, only computes features for those slot indices (keeps hybrid CPU FPS high!).
    """
    H, W = image_bgr.shape[:2]
    gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    blur_full = cv2.GaussianBlur(gray_full, (3, 3), 0)
    edges_full = cv2.Canny(blur_full, 50, 140)
    clahe32 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    target_indices = range(len(slots)) if indices is None else indices
    feats = []
    for idx in target_indices:
        s = slots[idx]
        mx, my = s.w * 0.10, s.h * 0.10
        x1 = max(0, int(s.x + mx))
        y1 = max(0, int(s.y + my))
        x2 = min(W, int(s.x + s.w - mx))
        y2 = min(H, int(s.y + s.h - my))
        if x2 - x1 < 4 or y2 - y1 < 4:
            x1, y1 = max(0, int(s.x)), max(0, int(s.y))
            x2, y2 = min(W, int(s.x + s.w)), min(H, int(s.y + s.h))
        if x2 <= x1 or y2 <= y1:
            feats.append(np.zeros(23, dtype=np.float32))
            continue

        g_crop = gray_full[y1:y2, x1:x2]
        e_crop = edges_full[y1:y2, x1:x2]
        lab_crop = lab_full[y1:y2, x1:x2]

        g32 = cv2.resize(g_crop, (32, 32), interpolation=cv2.INTER_AREA)
        g32_norm = clahe32.apply(g32)
        lbp = local_binary_pattern(g32_norm, P=8, R=1, method="uniform").astype(np.uint8)
        lbp_hist = np.bincount(lbp.ravel(), minlength=10).astype(np.float32)
        lbp_hist = np.sqrt(lbp_hist / max(1.0, float(lbp_hist.sum())))

        gx32 = cv2.Sobel(g32_norm, cv2.CV_32F, 1, 0, ksize=3)
        gy32 = cv2.Sobel(g32_norm, cv2.CV_32F, 0, 1, ksize=3)
        mag32 = cv2.magnitude(gx32, gy32)
        edges32 = cv2.Canny(g32_norm, 60, 150)
        lap32 = cv2.Laplacian(g32_norm, cv2.CV_32F)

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
        chroma_dist = float(np.sqrt(
            (lab_crop[:, :, 1].astype(np.float32) - 128.0) ** 2
            + (lab_crop[:, :, 2].astype(np.float32) - 128.0) ** 2
        ).mean())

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
    return np.asarray(feats, dtype=np.float32) if feats else np.zeros((0, 23), dtype=np.float32)


def centre_match(slots: Sequence[Slot], boxes: np.ndarray) -> np.ndarray:
    """Baseline rule: slot is occupied if any vehicle box centre lies inside the slot box."""
    occ = np.zeros(len(slots), dtype=int)
    if len(boxes) == 0:
        return occ
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    for i, s in enumerate(slots):
        if np.any((cx >= s.x) & (cx <= s.x + s.w) & (cy >= s.y) & (cy <= s.y + s.h)):
            occ[i] = 1
    return occ


def overlap_hungarian_match(
    slots: Sequence[Slot],
    boxes: np.ndarray,
    conf_thresh: float = LOCKED_CONF,
    overlap_thresh: float = LOCKED_OVERLAP,
    top_crop: float = LOCKED_TOP_CROP,
    one_to_one: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Geometry-aware lower-body footprint overlap + 1-to-1 Hungarian assignment.

    Returns:
      occupied: int array of shape (len(slots),) with 1 = BUSY, 0 = FREE
      matched_conf: float array of shape (len(slots),) storing the confidence of the
                    matched vehicle box (0.0 if FREE).
    """
    n_slots = len(slots)
    occ = np.zeros(n_slots, dtype=int)
    matched_conf = np.zeros(n_slots, dtype=np.float32)
    if len(boxes) == 0 or n_slots == 0:
        return occ, matched_conf

    keep = boxes[:, 4] >= conf_thresh
    boxes = boxes[keep]
    if len(boxes) == 0:
        return occ, matched_conf

    x1 = boxes[:, 0]
    y1 = boxes[:, 1] + (boxes[:, 3] - boxes[:, 1]) * top_crop
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    confs = boxes[:, 4]
    b_area = np.maximum(1.0, (x2 - x1) * (y2 - y1))

    scores = np.zeros((n_slots, len(boxes)), dtype=np.float32)
    for i, s in enumerate(slots):
        s_area = max(1.0, s.w * s.h)
        ix1 = np.maximum(s.x, x1)
        iy1 = np.maximum(s.y, y1)
        ix2 = np.minimum(s.x + s.w, x2)
        iy2 = np.minimum(s.y + s.h, y2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        gmean = inter / np.sqrt(s_area * b_area)
        scores[i] = np.where(gmean >= overlap_thresh, gmean, 0.0)

    if one_to_one:
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for r, c in zip(rows, cols):
            if scores[r, c] > 0.0:
                occ[r] = 1
                matched_conf[r] = float(confs[c])
    else:
        best_c = scores.argmax(axis=1)
        best_s = scores[np.arange(n_slots), best_c]
        mask = best_s > 0.0
        occ[mask] = 1
        matched_conf[mask] = confs[best_c[mask]]
    return occ, matched_conf


class ParkingDetector:
    """Unified CPU parking slot detector shared by CLI evaluation and Gradio app."""

    VALID_MODES = (
        "baseline",             # Official YOLO11n 640, conf=0.25, centre-in-slot
        "classical_rule",       # Pure rule-based Canny+Sobel threshold (zero ML)
        "classical_logreg",     # Standalone Classical CV features + LogisticRegression
        "yolo_tuned",           # +Imp1: YOLO11n imgsz=1024, conf=0.04, iou=0.60, classes=[2,3,5,7]
        "yolo_overlap",         # +Imp1 +Imp2: Lower-body overlap + 1-to-1 Hungarian
        "yolo_overlap_clahe",   # +Imp1 +Imp2 +Imp3: LAB-CLAHE illumination enhancement
        "final",                # Full system: +Imp1 +Imp2 +Imp3 +Imp4 (Classical low-conf filter)
    )

    def __init__(
        self,
        mode: str = "final",
        yolo_weights: str = DEFAULT_YOLO_WEIGHTS,
        classical_model_path: str | Path = DEFAULT_CLASSICAL_MODEL,
        device: str = "cpu",
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {self.VALID_MODES}")
        self.mode = mode
        self.device = device
        self.model = None
        self.classical_bundle = None

        if mode not in ("classical_rule", "classical_logreg"):
            self.model = YOLO(yolo_weights)

        if mode in ("classical_logreg", "final"):
            path = Path(classical_model_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Classical slot classifier not found at {path}. "
                    "Run `python train_classical.py` first."
                )
            self.classical_bundle = joblib.load(path)

    def predict(
        self, image_bgr: np.ndarray, slots: Sequence[Slot]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict per-slot occupancy (1=BUSY, 0=FREE) and return (occupied, vehicle_boxes)."""
        if self.mode == "classical_rule":
            feats = extract_classical_slot_features(image_bgr, slots)
            score = 0.5 * feats[:, 0] + 0.5 * feats[:, 3]
            occ = (score >= 0.73).astype(int)
            return occ, np.zeros((0, 6), dtype=np.float32)

        if self.mode == "classical_logreg":
            feats = extract_classical_slot_features(image_bgr, slots)
            scaler = self.classical_bundle["scaler"]
            clf = self.classical_bundle["clf"]
            occ = clf.predict(scaler.transform(feats)).astype(int)
            return occ, np.zeros((0, 6), dtype=np.float32)

        if self.mode == "baseline":
            res = self.model.predict(
                image_bgr, imgsz=640, conf=0.25, classes=BASELINE_CLASSES,
                device=self.device, verbose=False,
            )[0]
            boxes = res.boxes.data.cpu().numpy()
            return centre_match(slots, boxes), boxes

        # Tuned YOLO modes (all use the same yolo11n.pt!)
        use_clahe = self.mode in ("yolo_overlap_clahe", "final")
        inp = apply_clahe_lab(image_bgr) if use_clahe else image_bgr
        res = self.model.predict(
            inp, imgsz=LOCKED_IMGSZ, conf=LOCKED_CONF, iou=LOCKED_IOU,
            classes=TUNED_CLASSES, device=self.device, verbose=False,
        )[0]
        boxes = res.boxes.data.cpu().numpy()

        if self.mode == "yolo_tuned":
            return centre_match(slots, boxes), boxes

        occ, matched_conf = overlap_hungarian_match(
            slots, boxes,
            conf_thresh=LOCKED_CONF,
            overlap_thresh=LOCKED_OVERLAP,
            top_crop=LOCKED_TOP_CROP,
            one_to_one=True,
        )

        if self.mode == "final" and self.classical_bundle is not None:
            # Only verify ambiguous ultra-low-confidence matches (typically 0-3 slots per frame!)
            ambiguous_idx = [
                i for i in range(len(slots))
                if occ[i] == 1 and matched_conf[i] < LOCKED_LOW_CONF_UPPER
            ]
            if ambiguous_idx:
                feats = extract_classical_slot_features(image_bgr, slots, indices=ambiguous_idx)
                scaler = self.classical_bundle["scaler"]
                clf = self.classical_bundle["clf"]
                probs = clf.predict_proba(scaler.transform(feats))[:, 1]
                for slot_i, p_occ in zip(ambiguous_idx, probs):
                    if p_occ < LOCKED_CLASSICAL_REJECT_PROB:
                        occ[slot_i] = 0

        return occ, boxes

    def count_free(self, image_bgr: np.ndarray, slots: Sequence[Slot]) -> int:
        occ, _ = self.predict(image_bgr, slots)
        return int((occ == 0).sum())


def draw_predictions(
    image_bgr: np.ndarray,
    slots: Sequence[Slot],
    occupied: Sequence[int],
    boxes: Optional[np.ndarray] = None,
    show_boxes: bool = False,
) -> np.ndarray:
    """Render colored parking slots (GREEN = FREE, RED = BUSY) and summary banner."""
    vis = image_bgr.copy()
    if show_boxes and boxes is not None and len(boxes) > 0:
        for b in boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 1)

    free_cnt = 0
    busy_cnt = 0
    for s, state in zip(slots, occupied):
        p1 = (int(s.x), int(s.y))
        p2 = (int(s.x + s.w), int(s.y + s.h))
        if state == 0:
            free_cnt += 1
            color = (40, 210, 60)   # Green = FREE
        else:
            busy_cnt += 1
            color = (45, 55, 235)   # Red = BUSY
        cv2.rectangle(vis, p1, p2, color, 2)
        cv2.putText(
            vis, str(s.slot_id), (p1[0] + 3, max(12, p1[1] + 13)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA,
        )

    banner = f"FREE: {free_cnt}  |  BUSY: {busy_cnt}  |  TOTAL: {free_cnt + busy_cnt}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (20, 24, 30), -1)
    cv2.putText(vis, banner, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return vis
