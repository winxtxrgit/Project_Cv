# loco_cd.py : ผลละเอียดของค่าที่เลือก + ตรวจความนิ่งของ t สำหรับ C+D (เลือก t จาก 5 กล้อง วัดกล้องที่ 6)
import sys, json
sys.argv = sys.argv[:1] + sys.argv[1:]
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_d.py"), encoding="utf-8").read().split("grids = ")[0])   # โหลดข้อมูลและฟังก์ชันเดียวกัน
ts = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09] + [round(0.1 + 0.05 * k, 2) for k in range(17)]
tab = {t: counts("cover", t, use_c=True) for t in ts}
pred, chosen = {}, {}
for c in (2, 3, 4, 5, 8, 9):
    tr = [i for i in gt if CAM(i) != c]
    tc = min(ts, key=lambda t: err(tab[t], tr)); chosen[c] = tc
    pred.update({i: tab[tc][i] for i in gt if CAM(i) == c})
r = {"D_t0.05": report(counts("cover", 0.05)), "C+D_t0.35": report(tab[0.35]), "C+D_LOCO": report(pred), "C+D_loco_t": chosen}
print(json.dumps(r, indent=1)); json.dump(r, open(os.path.join(out_dir, "chosen_results.json"), "w"), indent=1)
