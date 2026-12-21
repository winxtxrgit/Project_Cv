# show_d_cases.py : ภาพตัวอย่างวิธี D บนกล้อง tuning  ม่วง = D แก้ถูก (baseline พลาดเพราะจุดกลางหลุดกรอบ)
# ส้ม = D ทำผิดใหม่ (กรอบรถคันข้าง ๆ เกยช่องว่าง) · แดง = ยังพลาด · เขียว = ถูก · ฟ้า = กรอบรถจาก YOLO
import sys, os, csv, numpy as np, cv2
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "method_c"))
from rules import slot_busy
from slot_features import load_slots
root, dets_f, slots_csv, t, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
os.makedirs(out_dir, exist_ok=True)
dets = dict(np.load(dets_f)); lab = defaultdict(dict); path = {}
for r in csv.DictReader(open(slots_csv)): lab[r["item"]][int(r["slot"])] = int(r["label_busy"])
for r in csv.DictReader(open(os.path.join(os.path.dirname(slots_csv), "images.csv"))): path[r["item"]] = r["path"]
kinds, cnt = {}, defaultdict(lambda: defaultdict(int))
for item in lab:
    sl = load_slots(os.path.join(root, f"camera{int(item.split('_')[0][6:])}.csv"))
    b0 = slot_busy(dets[item][:, :4], sl, "centre"); b1 = slot_busy(dets[item][:, :4], sl, "cover", t)
    k = {}
    for s, a, b in zip(sl, b0, b1):
        L = lab[item].get(s[0])
        if L is None: continue
        k[s] = "fixed" if (not a and b and L) else "new_wrong" if (not a and b and not L) else "ok" if b == bool(L) else "still_wrong"
        cnt[item][k[s]] += 1
    kinds[item] = k
tot = defaultdict(int)
for i in cnt:
    for a, v in cnt[i].items(): tot[a] += v
print(dict(tot))
col = {"ok": (0, 200, 0), "fixed": (255, 0, 200), "new_wrong": (0, 140, 255), "still_wrong": (0, 0, 255)}
for why in ("fixed", "new_wrong"):
    item = max(cnt, key=lambda i: cnt[i][why]); img = cv2.imread(os.path.join(root, path[item]))
    for x1, y1, x2, y2, _ in dets[item]: cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 1)
    for (sid, x, y, w, h), k in kinds[item].items():
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col[k], 1 if k == "ok" else 3)
    txt = f"{item} rule cover>={t}: fixed {cnt[item]['fixed']} new wrong {cnt[item]['new_wrong']} still wrong {cnt[item]['still_wrong']}"
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4); cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    f = os.path.join(out_dir, f"D_{why}_{item}.jpg"); cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(f)
