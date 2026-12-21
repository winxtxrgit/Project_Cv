# slot_features.py : ตัดภาพช่องจอดแต่ละช่องออกมา แล้วคำนวณ feature แบบ classical (ใช้ร่วมกันทั้งตอนฝึกและตอนรันจริง)
#
# ขั้นตอนต่อ 1 ภาพ:
#   ภาพสี -> ภาพเทา -> CLAHE (เกลี่ยความสว่างเฉพาะที่ ลดผลจากแดดจ้า/เงา) -> ตัดกรอบช่องจอด -> ย่อเป็น 64x64
#   feature ของแต่ละช่อง:
#     - LBP แบบ uniform P=8 R=1 แยก 4 ส่วน (2x2) ได้ 4 x 10 = 40 ค่า   (texture: พื้นถนนเรียบ / รถมีขอบ มุม ไฟ กระจก)
#     - LBP แบบ uniform P=16 R=2 ทั้งช่อง 18 ค่า                        (texture หยาบกว่า)
#     - ความหนาแน่นของขอบ (Canny) 1 ค่า และส่วนเบี่ยงเบนมาตรฐานของความสว่าง 1 ค่า
#     - HOG (ทิศทางของขอบ) 324 ค่า  ใช้เฉพาะบางการทดลอง
import numpy as np
import cv2
from skimage.feature import local_binary_pattern, hog

SIZE = 64
SX, SY = 1000 / 2592, 750 / 1944          # cameraN.csv เป็นพิกัดภาพ 2592x1944 ภาพที่ใช้คือ 1000x750
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def load_slots(csv_path):
    """อ่าน cameraN.csv -> list ของ (slot_id, x, y, w, h) ในพิกัดภาพ 1000x750"""
    import csv
    out = []
    for r in csv.DictReader(open(csv_path, newline="")):
        out.append((int(r["SlotId"]), float(r["X"]) * SX, float(r["Y"]) * SY, float(r["W"]) * SX, float(r["H"]) * SY))
    return out


def prepare(img_bgr):
    """ภาพสี -> ภาพเทาที่ผ่าน CLAHE แล้ว (ทำครั้งเดียวต่อภาพ)"""
    return _clahe.apply(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))


def crop(gray, box, size=SIZE):
    """ตัดกรอบ (x, y, w, h) ออกจากภาพเทา ตัดส่วนที่เลยขอบภาพทิ้ง แล้วย่อเป็น size x size"""
    x, y, w, h = box
    H, W = gray.shape
    x1, y1 = max(int(x), 0), max(int(y), 0)
    x2, y2 = min(int(x + w), W), min(int(y + h), H)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return cv2.resize(gray[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def lbp_hist(patch, P, R):
    """ฮิสโตแกรมของ uniform LBP (P+2 ช่อง) ทำให้ผลรวม = 1"""
    codes = local_binary_pattern(patch, P, R, method="uniform")
    h, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2))
    return h / max(h.sum(), 1)


def features(patch):
    """คืนค่า (lbp_feat 60 ค่า, hog_feat 324 ค่า)  lbp_feat = LBP 2x2 + LBP16 + edge density + std"""
    half = SIZE // 2
    parts = [lbp_hist(patch[r:r + half, c:c + half], 8, 1) for r in (0, half) for c in (0, half)]
    parts.append(lbp_hist(patch, 16, 2))
    edges = cv2.Canny(patch, 50, 150)
    extra = np.array([edges.mean() / 255.0, patch.std() / 64.0])
    lbp_feat = np.concatenate(parts + [extra]).astype(np.float32)
    hog_feat = hog(patch, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
                   feature_vector=True).astype(np.float32)
    return lbp_feat, hog_feat


EDGE_COL = 58          # ตำแหน่งของค่า edge density ใน lbp_feat (ใช้กับกฎ classical แบบไม่ต้องฝึก)
