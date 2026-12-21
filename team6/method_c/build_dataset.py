# build_dataset.py : สร้างชุดข้อมูลฝึก (feature ของทุกช่องจอด) จาก label  ทำ offline ครั้งเดียว
# ใช้ได้เฉพาะกล้อง 2, 3, 4, 5, 8, 9 (กติกาข้อ 8) และ PKLot  ห้ามแตะกล้อง 1, 6, 7
#
# วิธีใช้: python build_dataset.py CNR_DATA_FOLDER PKLOT_FOLDER OUT_DIR [PKLOT_IMAGES_PER_LOT]
import sys, os, csv, glob, random
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from slot_features import load_slots, prepare, crop, features

TUNING_CAMS = {2, 3, 4, 5, 8, 9}
WEATHER = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}


def build_cnr(root):
    labels = {}                                             # (cam, datetime) -> {slot: occ}
    weather = {}
    for r in csv.DictReader(open(os.path.join(root, "CNRPark+EXT.csv"), newline="")):
        if not r["camera"].isdigit():
            continue
        cam = int(r["camera"])
        if cam not in TUNING_CAMS:                          # กล้องทดสอบ 1, 6, 7 ไม่ใช้เด็ดขาด
            continue
        k = (cam, r["datetime"])
        labels.setdefault(k, {})[int(r["slot_id"])] = int(r["occupancy"])
        weather[k] = WEATHER[r["weather"]]
    slots = {c: load_slots(os.path.join(root, f"camera{c}.csv")) for c in TUNING_CAMS}
    L, Hh, Y, CAM, ITEM, SLOT = [], [], [], [], [], []
    missing = 0
    for (cam, dt), occ in sorted(labels.items()):
        day, hhmm = dt.split("_")
        name = f"{day}_{hhmm.replace('.', '')}"
        p = os.path.join(root, "FULL_IMAGE_1000x750", weather[(cam, dt)], day, f"camera{cam}", name + ".jpg")
        img = cv2.imread(p)
        if img is None:
            missing += 1
            continue
        g = prepare(img)
        for sid, x, y, w, h in slots[cam]:
            if sid not in occ:
                continue
            patch = crop(g, (x, y, w, h))
            if patch is None:
                continue
            lf, hf = features(patch)
            L.append(lf); Hh.append(hf); Y.append(occ[sid]); CAM.append(cam)
            ITEM.append(f"camera{cam}_{name}"); SLOT.append(sid)
    print("CNR images", len(labels) - missing, "missing", missing, "patches", len(Y))
    return dict(lbp=np.array(L), hog=np.array(Hh), y=np.array(Y), cam=np.array(CAM),
                item=np.array(ITEM), slot=np.array(SLOT))


def build_pklot(root, per_lot, seed=0):
    """PKLot: ภาพเต็ม + xml บอกช่องจอด (contour) และ occupied  เอาบางภาพจากแต่ละลาน"""
    rnd = random.Random(seed)
    L, Hh, Y, LOT = [], [], [], []
    for lot in ("PUCPR", "UFPR04", "UFPR05"):
        xmls = sorted(glob.glob(os.path.join(root, lot, "*", "*", "*.xml")))
        for xp in rnd.sample(xmls, min(per_lot, len(xmls))):
            img = cv2.imread(xp[:-4] + ".jpg")
            if img is None:
                continue
            # PKLot เป็นภาพ 1280x720 ย่อให้ใกล้ขนาดภาพ CNR (1000 กว้าง) ก่อนทำ CLAHE ให้ texture สเกลใกล้กัน
            s = 1000 / img.shape[1]
            g = prepare(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
            for sp in ET.parse(xp).getroot().iter("space"):
                if sp.get("occupied") is None:
                    continue
                pts = np.array([[float(p.get("x")), float(p.get("y"))] for p in sp.iter("point")]) * s
                if len(pts) < 3:
                    continue
                x1, y1 = pts.min(0); x2, y2 = pts.max(0)
                patch = crop(g, (x1, y1, x2 - x1, y2 - y1))
                if patch is None:
                    continue
                lf, hf = features(patch)
                L.append(lf); Hh.append(hf); Y.append(int(sp.get("occupied"))); LOT.append(lot)
    print("PKLot patches", len(Y))
    return dict(lbp=np.array(L), hog=np.array(Hh), y=np.array(Y), lot=np.array(LOT))


if __name__ == "__main__":
    cnr_root, pk_root, out_dir = sys.argv[1:4]
    per_lot = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "cnr_tuning_cams.npz"), **build_cnr(cnr_root))
    np.savez_compressed(os.path.join(out_dir, "pklot.npz"), **build_pklot(pk_root, per_lot))
