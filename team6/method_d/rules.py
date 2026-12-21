# rules.py : กฎเรขาคณิต (classical ล้วน ไม่มีการเรียนรู้) ตัดสินว่ากรอบรถคันไหน "อยู่ใน" ช่องจอดไหน
#
# baseline : ช่องมีรถ ถ้าจุดกึ่งกลางของกรอบรถอยู่ในกรอบช่อง
# cover    : ช่องมีรถ ถ้ามีกรอบรถทับกรอบช่อง >= t ของพื้นที่ช่อง           (พื้นที่ซ้อนทับ / พื้นที่ช่อง)
# bottom   : ช่องมีรถ ถ้าจุดกึ่งกลางขอบล่างของกรอบรถ (ล้อ/พื้น) อยู่ในกรอบช่อง
# point_f  : ช่องมีรถ ถ้าจุด (กึ่งกลางแนวนอน, y1 + f x ความสูงกรอบ) อยู่ในกรอบช่อง  f = 0.5 คือ baseline, 1.0 คือ bottom
# centre_or_cover : baseline หรือ cover >= t  (เพิ่มช่องที่ baseline พลาดเพราะจุดกลางหลุดกรอบ)
import numpy as np


def slot_busy(boxes, slots, rule, t=None):
    """boxes: array N x 4 (x1, y1, x2, y2) · slots: list ของ (id, x, y, w, h) · คืน list ของ True/False ต่อช่อง"""
    out = []
    if len(boxes) == 0:
        return [False] * len(slots)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    for sid, x, y, w, h in slots:
        def inside(px, py):
            return bool(np.any((px >= x) & (px <= x + w) & (py >= y) & (py <= y + h)))
        ix = np.clip(np.minimum(x2, x + w) - np.maximum(x1, x), 0, None)
        iy = np.clip(np.minimum(y2, y + h) - np.maximum(y1, y), 0, None)
        cover = (ix * iy).max() / (w * h)
        cx = (x1 + x2) / 2
        if rule == "centre":
            b = inside(cx, (y1 + y2) / 2)
        elif rule == "cover":
            b = cover >= t
        elif rule == "point":
            b = inside(cx, y1 + t * (y2 - y1))
        elif rule == "centre_or_cover":
            b = inside(cx, (y1 + y2) / 2) or cover >= t
        else:
            raise ValueError(rule)
        out.append(b)
    return out
