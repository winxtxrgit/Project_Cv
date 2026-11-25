"""CPU parking occupancy methods. Ground truth is only used by the evaluator."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.feature import local_binary_pattern


def texture_features(image, slots):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = []
    target = np.float32([[0, 0], [47, 0], [47, 47], [0, 47]])
    for _, points, _ in slots:
        corners = np.asarray(points, np.float32)
        if len(corners) != 4:
            corners = cv2.boxPoints(cv2.minAreaRect(corners))
        # Order clockwise from the top-left corner.
        delta = corners - corners.mean(axis=0)
        corners = corners[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
        corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)
        matrix = cv2.getPerspectiveTransform(corners, target)
        crop = cv2.warpPerspective(gray, matrix, (48, 48), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        lbp = local_binary_pattern(crop, 8, 1, method="uniform").astype(np.uint8)
        cells = [lbp, lbp[:24,:24], lbp[:24,24:], lbp[24:,:24], lbp[24:,24:]]
        features.append(np.concatenate([np.sqrt(np.bincount(c.ravel(), minlength=10) / c.size)
                                        for c in cells]))
    return np.asarray(features, dtype=np.float32)


def vehicle_boxes(model, image, size):
    return model.predict(image, imgsz=size, conf=0.04, classes=[2, 3, 5, 7],
                         device="cpu", verbose=False)[0].boxes.data.cpu().numpy()


def match_slots(slots, boxes, min_conf, min_overlap):
    """Assign one vehicle per slot by area overlap with a lower vehicle box."""
    boxes = boxes[boxes[:, 4] >= min_conf]
    scores = np.zeros((len(slots), len(boxes)))
    if not scores.size:
        return np.zeros(len(slots), dtype=int)
    # A vehicle's lower half is closer to its parking footprint in oblique views.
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
            score = overlap / max(1, np.sqrt(area * box_area))
            if score >= min_overlap:
                scores[i, j] = score
    rows, cols = linear_sum_assignment(scores, maximize=True)
    predictions = np.zeros(len(slots), dtype=int)
    predictions[rows] = scores[rows, cols] > 0
    return predictions
