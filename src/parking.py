"""CPU parking occupancy methods. Ground truth is only used by the evaluator."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.feature import local_binary_pattern


def warp_slot(image, points, size=48):
    """Homography from the slot's 4 corners to a size x size square (classical alignment)."""
    corners = np.asarray(points, np.float32)
    if len(corners) != 4:
        corners = cv2.boxPoints(cv2.minAreaRect(corners))
    # Order clockwise from the top-left corner.
    delta = corners - corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)
    target = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def lbp_histogram(crop):
    lbp = local_binary_pattern(crop, 8, 1, method="uniform").astype(np.uint8)
    cells = [lbp, lbp[:24, :24], lbp[:24, 24:], lbp[24:, :24], lbp[24:, 24:]]
    return np.concatenate([np.sqrt(np.bincount(c.ravel(), minlength=10) / c.size) for c in cells])


def texture_features(image, slots):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.asarray([lbp_histogram(warp_slot(gray, points)) for _, points, _ in slots], dtype=np.float32)


def appearance_features(image, slots):
    """LBP histogram + brightness-independent statistics of each warped slot.

    Extra columns: Canny edge density, grey-level std / mean, saturation mean and std,
    and the slot's grey mean relative to the whole parking area (a car is a local outlier).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    crops = [warp_slot(gray, p) for _, p, _ in slots]
    lot_mean = float(np.mean([c.mean() for c in crops])) + 1e-3
    rows = []
    for crop, (_, points, _) in zip(crops, slots):
        sat = warp_slot(saturation, points).astype(np.float32)
        edges = cv2.Canny(cv2.GaussianBlur(crop, (3, 3), 0), 50, 150)
        mean = crop.mean() + 1e-3
        rows.append(np.r_[lbp_histogram(crop), (edges > 0).mean(), crop.std() / mean,
                          sat.mean() / 255, sat.std() / 255, mean / lot_mean])
    return np.asarray(rows, dtype=np.float32)


VEHICLES = [2, 3, 5, 7]  # COCO car, motorcycle, bus, truck


def clahe(image, clip=2.0, tiles=8):
    """Contrast-limited histogram equalisation on the L channel (lifts cars out of shadow)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def vehicle_boxes(model, image, size, augment=False):
    return model.predict(image, imgsz=size, conf=0.04, classes=VEHICLES, augment=augment,
                         device="cpu", verbose=False)[0].boxes.data.cpu().numpy()


def slot_widths(slots):
    """Short side of each slot's minimum-area rectangle, in source pixels (about one car width)."""
    return np.array([min(cv2.minAreaRect(np.asarray(p, np.float32))[1]) for _, p, _ in slots])


def adaptive_size(image_shape, slots, target, quantile=10, low=640, high=2880):
    """Input size that makes the narrow (far) slots about `target` pixels wide after resizing.

    A fixed imgsz gives different car sizes on different cameras: at 1600 a PUCPR slot is
    ~49 px wide but a CNRPark-EXT slot ~104 px. The slot polygons are known for every camera
    at install time, so the scale can follow the camera instead of being one number.
    """
    width = max(1.0, float(np.percentile(slot_widths(slots), quantile)))
    size = max(image_shape[:2]) * target / width
    return int(np.clip(np.ceil(size / 32) * 32, low, high))


def slots_roi(slots, shape, pad=0.06):
    """Bounding box (x1, y1, x2, y2) of all slots, padded so cars that stick out are kept.

    Oblique cameras see the roof of a car above its slot, so the top gets twice the padding.
    """
    pts = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for _, p, _ in slots])
    (left, upper), (right, lower) = pts.min(axis=0), pts.max(axis=0)
    w, h = right - left, lower - upper
    return (max(0, int(left - pad * w)), max(0, int(upper - 2 * pad * h)),
            min(shape[1], int(np.ceil(right + pad * w))), min(shape[0], int(np.ceil(lower + pad * h))))


def roi_size(image_shape, roi, size):
    """Input size for the crop that keeps the same pixels-per-car as `size` on the full frame."""
    x1, y1, x2, y2 = roi
    scale = size / max(image_shape[:2])  # Ultralytics resizes the long side to imgsz
    return max(64, int(np.ceil(max(x2 - x1, y2 - y1) * scale / 32)) * 32)


def vehicle_boxes_roi(model, image, slots, size):
    """Detect only inside the slot area. Same scale as `size` on the full frame, fewer pixels."""
    roi = slots_roi(slots, image.shape)
    x1, y1, x2, y2 = roi
    if x2 <= x1 or y2 <= y1:  # slots entirely outside the frame
        return np.empty((0, 6), np.float32)
    boxes = vehicle_boxes(model, np.ascontiguousarray(image[y1:y2, x1:x2]), roi_size(image.shape, roi, size))
    boxes[:, [0, 2]] += x1
    boxes[:, [1, 3]] += y1
    return boxes


def overlap_scores(slots, boxes):
    """Score[i, j] = area shared by slot i and the lower 68% of box j / geometric mean of both areas."""
    scores = np.zeros((len(slots), len(boxes)))
    if not scores.size:
        return scores
    # A vehicle's lower part is closer to its parking footprint in oblique views.
    x1, y1, x2, y2 = boxes[:, :4].T
    top = y1 + (y2 - y1) * 0.32
    rectangles = np.stack([np.c_[x1, top], np.c_[x2, top], np.c_[x2, y2], np.c_[x1, y2]], axis=1)
    for i, (_, points, _) in enumerate(slots):
        poly = cv2.convexHull(np.asarray(points, np.float32))
        left, upper = poly.min(axis=0)[0]
        right, lower = poly.max(axis=0)[0]
        indices = np.flatnonzero((x1 < right) & (x2 > left) & (top < lower) & (y2 > upper))
        area = cv2.contourArea(poly)
        for j in indices:
            overlap, _ = cv2.intersectConvexConvex(poly, rectangles[j])
            box_area = (x2[j] - x1[j]) * (y2[j] - top[j])
            scores[i, j] = overlap / max(1, np.sqrt(area * box_area))
    return scores


def match_scores(slots, boxes, min_conf, min_overlap):
    """Per-slot score of the vehicle assigned to it (0 = none), one vehicle per slot."""
    boxes = boxes[boxes[:, 4] >= min_conf]
    scores = overlap_scores(slots, boxes)
    if not scores.size:
        return np.zeros(len(slots))
    scores[scores < min_overlap] = 0
    rows, cols = linear_sum_assignment(scores, maximize=True)
    assigned = np.zeros(len(slots))
    assigned[rows] = scores[rows, cols]
    return assigned


def match_slots(slots, boxes, min_conf, min_overlap):
    """Assign one vehicle per slot by area overlap with a lower vehicle box."""
    return (match_scores(slots, boxes, min_conf, min_overlap) > 0).astype(int)


def detector_features(slots, boxes, min_conf=0.04, min_overlap=0.18):
    """Per-slot numbers that describe what the detector saw, for the fusion classifier.

    Columns: assigned overlap, confidence of the assigned box, best overlap of any box,
    confidence of the best-overlap box, number of boxes touching the slot.
    """
    boxes = boxes[boxes[:, 4] >= min_conf]
    out = np.zeros((len(slots), 5), np.float32)
    if not len(boxes):
        return out
    raw = overlap_scores(slots, boxes)
    kept = np.where(raw >= min_overlap, raw, 0)
    rows, cols = linear_sum_assignment(kept, maximize=True)
    for r, c in zip(rows, cols):
        if kept[r, c] > 0:
            out[r, 0], out[r, 1] = kept[r, c], boxes[c, 4]
    best = raw.argmax(axis=1)
    out[:, 2] = raw.max(axis=1)
    out[:, 3] = np.where(out[:, 2] > 0, boxes[best, 4], 0)
    out[:, 4] = (raw > 0.05).sum(axis=1)
    return out
