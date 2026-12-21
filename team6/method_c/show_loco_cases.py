# show_loco_cases.py : วาดภาพตัวอย่างของวิธี C (คะแนนแบบ LOCO = กล้องนั้นไม่ได้อยู่ในชุดฝึก)
# ม่วง = YOLO บอกว่าง แต่วิธี C แก้เป็นมีรถถูกต้อง · แดง = ยังพลาด (มีรถแต่ยังนับว่าง)
# ส้ม = วิธี C แก้ผิด (ว่างจริงแต่ไปบอกว่ามีรถ) · เขียว = ถูกอยู่แล้ว
import sys, os, csv, numpy as np, cv2
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slot_features import load_slots
root, slots_csv, scores_npy, cache, tau, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), sys.argv[6]
os.makedirs(out_dir, exist_ok=True)
d = np.load(os.path.join(cache, "cnr_tuning_cams.npz")); s = np.load(scores_npy)
sc = {(it, int(sl)): v for it, sl, v in zip(d["item"], d["slot"], s)}
img_of, kinds = {}, defaultdict(dict)
cnt = defaultdict(lambda: defaultdict(int))
for r in csv.DictReader(open(slots_csv)):
    k = (r["item"], int(r["slot"])); yb, lb = int(r["pred_busy"]), int(r["label_busy"])
    c = sc[k] >= tau and not yb
    kind = "ok" if (yb or c) == bool(lb) and not c else "fixed" if c and lb else "new_false_busy" if c else "still_missed" if lb else "other"
    kinds[r["item"]][int(r["slot"])] = kind; cnt[r["item"]][kind] += 1
paths = {}
for l in open(os.path.join(os.path.dirname(slots_csv), "images.csv")):
    pass
for r in csv.DictReader(open(os.path.join(os.path.dirname(slots_csv), "images.csv"))):
    paths[r["item"]] = r["path"]
pick = {"fixed": max(cnt, key=lambda i: cnt[i]["fixed"]),
        "new_false_busy": max(cnt, key=lambda i: cnt[i]["new_false_busy"]),
        "still_missed": max(cnt, key=lambda i: cnt[i]["still_missed"])}
col = {"ok": (0, 200, 0), "fixed": (255, 0, 200), "still_missed": (0, 0, 255), "new_false_busy": (0, 140, 255), "other": (0, 140, 255)}
tot = defaultdict(int)
for i in cnt:
    for k, v in cnt[i].items(): tot[k] += v
print("LOCO slot totals:", dict(tot))
for why, item in pick.items():
    cam = int(item.split("_")[0][6:]); img = cv2.imread(os.path.join(root, paths[item]))
    for sid, x, y, w, h in load_slots(os.path.join(root, f"camera{cam}.csv")):
        k = kinds[item].get(sid)
        if k is None: continue
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col[k], 1 if k == "ok" else 3)
    t = f"{item}  fixed {cnt[item]['fixed']}  still missed {cnt[item]['still_missed']}  wrongly busy {cnt[item]['new_false_busy']}"
    cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4); cv2.putText(img, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    f = os.path.join(out_dir, f"{why}_{item}.jpg"); cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(why, f)
