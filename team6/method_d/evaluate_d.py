# evaluate_d.py : ลองกฎเรขาคณิตหลายแบบ x ค่า t บนกล้องปรับค่า 2, 3, 4, 5, 8, 9 เท่านั้น แล้วเลือกค่าที่ดีที่สุด
# ไม่มีการเรียนรู้: แค่ลองค่า t ทีละค่า (grid search) แล้วดู error รวม
# ตรวจความนิ่ง: เลือก t จาก 5 กล้อง แล้ววัดกับกล้องที่ 6 (leave-one-camera-out) วนครบ 6 กล้อง
# C+D: ใช้กฎ D ก่อน แล้วให้วิธี C (คะแนน LOCO เดิม ไม่ฝึกใหม่) ดูช่องที่ยังว่าง
#
# วิธีใช้: python evaluate_d.py DATA_FOLDER DETS_TUNING.npz GT_TUNING.csv HARD_SET.txt C_CACHE_DIR C_LOCO_SCORES.npy OUT_DIR
import sys, os, csv, json
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "method_c"))
from rules import slot_busy
from slot_features import load_slots

root, dets_f, gt_f, hard_f, c_cache, c_scores_f, out_dir = sys.argv[1:8]
os.makedirs(out_dir, exist_ok=True)
dets = dict(np.load(dets_f))
gt = {r["item"]: int(r["true"]) for r in csv.DictReader(open(gt_f))}
hard = {l.strip().split("/")[-2] + "_" + os.path.basename(l.strip())[:-4] for l in open(hard_f) if l.strip()}
slots = {c: load_slots(os.path.join(root, f"camera{c}.csv")) for c in (2, 3, 4, 5, 8, 9)}
cd = np.load(os.path.join(c_cache, "cnr_tuning_cams.npz")); cs = np.load(c_scores_f)
c_score = {(it, int(sl)): float(v) for it, sl, v in zip(cd["item"], cd["slot"], cs)}
C_TAU = 0.314
CAM = lambda item: int(item.split("_")[0][6:])


def counts(rule, t, use_c=False):
    """จำนวนช่องว่างที่ระบบนับได้ ต่อภาพ"""
    out = {}
    for item in gt:
        sl = slots[CAM(item)]
        busy = slot_busy(dets[item][:, :4], sl, rule, t)
        if use_c:
            busy = [b or c_score.get((item, s[0]), -9) >= C_TAU for b, s in zip(busy, sl)]
        out[item] = sum(not b for b in busy)
    return out


def err(pred, items):
    T = sum(gt[i] for i in items); E = sum(abs(pred[i] - gt[i]) for i in items)
    return 100 * E / T


def report(pred):
    per = {f"camera{c}": round(err(pred, [i for i in gt if CAM(i) == c]), 1) for c in (2, 3, 4, 5, 8, 9)}
    return dict(err=round(err(pred, list(gt)), 2), hard=round(err(pred, [i for i in gt if i in hard]), 1), per_cam=per,
                signed=sum(pred[i] - gt[i] for i in gt))


FINE = np.round(np.concatenate([np.arange(0.0, 0.10, 0.01), np.arange(0.10, 0.91, 0.05)]), 2)
grids = {"cover": FINE, "point": np.round(np.arange(0.5, 1.01, 0.05), 2),
         "centre_or_cover": FINE}
table = {}
for rule, ts in grids.items():
    for t in ts:
        table[(rule, float(t))] = counts(rule, float(t))
base = counts("centre", None)
results = {"baseline": report(base)}
best = {}
for rule, ts in grids.items():
    curve = {float(t): round(err(table[(rule, float(t))], list(gt)), 2) for t in ts}
    tb = min(curve, key=curve.get)
    # LOCO: เลือก t จาก 5 กล้อง แล้ววัดกล้องที่ 6
    loco_pred, loco_t = {}, {}
    for c in (2, 3, 4, 5, 8, 9):
        tr = [i for i in gt if CAM(i) != c]
        tc = min((float(t) for t in ts), key=lambda t: err(table[(rule, t)], tr))
        loco_t[c] = tc
        for i in gt:
            if CAM(i) == c:
                loco_pred[i] = table[(rule, tc)][i]
    best[rule] = tb
    results[rule] = dict(curve=curve, best_t=tb, at_best=report(table[(rule, tb)]),
                         loco_t=loco_t, loco=report(loco_pred))
    print(f"{rule:16s} best t={tb} tuning={curve[tb]}% hard={results[rule]['at_best']['hard']}% "
          f"LOCO={results[rule]['loco']['err']}% loco_t={loco_t}", flush=True)
print("baseline", results["baseline"])
# C+D : กฎ cover ที่ t ที่เลือก แล้ววิธี C (แช่แข็ง, คะแนน LOCO) ดูช่องที่ยังว่าง  และ C อย่างเดียวไว้เทียบ
tD = best["cover"]
results["C_only"] = report(counts("centre", None, use_c=True))
results["C+D"] = report(counts("cover", tD, use_c=True))
results["C+D_curve"] = {float(t): round(err(counts("cover", float(t), use_c=True), list(gt)), 2) for t in grids["cover"]}
print("C only", results["C_only"]); print("C+D at t", tD, results["C+D"]); print("C+D curve", results["C+D_curve"])
print("D at t", tD, results["cover"]["at_best"])
json.dump(results, open(os.path.join(out_dir, "grid_results.json"), "w"), indent=1)
