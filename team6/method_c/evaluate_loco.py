# evaluate_loco.py : วัดผลวิธี C แบบ leave-one-camera-out (LOCO) บนกล้องปรับค่า 2, 3, 4, 5, 8, 9 เท่านั้น
#
# ทำทีละกล้อง: ฝึกตัวจำแนกด้วย 5 กล้องที่เหลือ (+PKLot ถ้าเลือก) แล้วให้คะแนนช่องจอดของกล้องที่เก็บไว้
# => ตัวเลขที่ได้คือ "ถ้าเจอกล้องที่ไม่เคยเห็น จะได้ผลประมาณนี้" เหมือนตอนเจอกล้อง 1, 6, 7 จริง
#
# ระบบ:  ช่องไหน YOLO บอกว่าว่าง  ถ้าตัวจำแนกให้คะแนน "มีรถ" >= tau  -> เปลี่ยนเป็นมีรถ
# tau เลือกจากผลรวม error ของ 305 ภาพ tuning (คะแนน LOCO)  ไม่ใช้กล้อง 1, 6, 7 เลย
#
# วิธีใช้: python evaluate_loco.py CACHE_DIR SLOTS_CSV GT_TUNING_CSV HARD_SET_TXT OUT_DIR
import sys, os, csv, time, json
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

cache, slots_csv, gt_csv, hard_txt, out_dir = sys.argv[1:6]
os.makedirs(out_dir, exist_ok=True)
cnr = dict(np.load(os.path.join(cache, "cnr_tuning_cams.npz")))
pk = dict(np.load(os.path.join(cache, "pklot.npz")))
CAMS = [2, 3, 4, 5, 8, 9]
rng = np.random.default_rng(0)

# ช่องจอดของภาพ tuning: ผลของ YOLO (จาก error_analysis) + label
yolo = {}
for r in csv.DictReader(open(slots_csv)):
    yolo[(r["item"], int(r["slot"]))] = (int(r["pred_busy"]), int(r["label_busy"]))
gt = {r["item"]: int(r["true"]) for r in csv.DictReader(open(gt_csv))}
hard = set()
for l in open(hard_txt):
    l = l.strip()
    if l:
        hard.add(l.split("/")[-2] + "_" + os.path.basename(l)[:-4])
row_of = {(it, int(s)): i for i, (it, s) in enumerate(zip(cnr["item"], cnr["slot"]))}
eval_keys = [k for k in yolo if k in row_of]
assert len(eval_keys) == len(yolo), "some tuning slots have no features"
eval_rows = np.array([row_of[k] for k in eval_keys])


def X(d, feat):
    return d["lbp"] if feat == "lbp" else np.hstack([d["lbp"], d["hog"]])


def make_clf(kind):
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1))
    return make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=5000))


def score(clf, Xt):
    m = clf[-1]
    return clf.predict_proba(Xt)[:, 1] if hasattr(m, "predict_proba") and not isinstance(m, LinearSVC) else clf.decision_function(Xt)


def loco_scores(kind, feat, use_pk, knn_cap=30000):
    """คะแนน 'มีรถ' ของทุกช่องใน tuning images แบบ LOCO + ความแม่นระดับช่องของกล้องที่เก็บไว้"""
    s = np.zeros(len(cnr["y"]), np.float32)
    acc = {}
    Xall = X(cnr, feat)
    t0 = time.time()
    for c in CAMS:
        tr = np.where(cnr["cam"] != c)[0]
        te = np.where(cnr["cam"] == c)[0]
        Xtr, ytr = Xall[tr], cnr["y"][tr]
        if use_pk:
            Xtr = np.vstack([Xtr, X(pk, feat)]); ytr = np.concatenate([ytr, pk["y"]])
        if kind == "knn" and len(ytr) > knn_cap:          # kNN ช้าเมื่อข้อมูลเยอะ สุ่มเหลือ 30,000 ตัวอย่าง
            pick = rng.choice(len(ytr), knn_cap, replace=False); Xtr, ytr = Xtr[pick], ytr[pick]
        clf = make_clf(kind).fit(Xtr, ytr)
        s[te] = score(clf, Xall[te])
        thr = 0.5 if kind == "knn" else 0.0
        acc[c] = float(((s[te] >= thr) == (cnr["y"][te] == 1)).mean())
    return s, acc, time.time() - t0


def pipeline_error(scores_eval, tau):
    """นับช่องว่างต่อภาพ: ว่าง = YOLO ว่าง และ คะแนน < tau  แล้วคิด error แบบ score.py"""
    free = defaultdict(int)
    for (item, slot), sc in zip(eval_keys, scores_eval):
        yb, _ = yolo[(item, slot)]
        busy = yb == 1 or sc >= tau
        free[item] += not busy
    per = defaultdict(lambda: [0, 0]); hs = [0, 0]
    for item, t in gt.items():
        cam = item.split("_")[0]
        e = abs(free.get(item, 0) - t)
        per[cam][0] += t; per[cam][1] += e
        if item in hard:
            hs[0] += t; hs[1] += e
    T = sum(v[0] for v in per.values()); E = sum(v[1] for v in per.values())
    return 100 * E / T, {k: round(100 * v[1] / v[0], 1) for k, v in sorted(per.items())}, 100 * hs[1] / hs[0]


def best_tau(scores_eval):
    yfree = np.array([yolo[k][0] == 0 for k in eval_keys])
    cand = np.unique(np.quantile(scores_eval[yfree], np.linspace(0.0, 1.0, 201)))
    cand = np.append(cand, np.inf)                          # inf = ไม่เปลี่ยนอะไรเลย (= baseline)
    best = min(cand, key=lambda t: pipeline_error(scores_eval, t)[0])
    return float(best)


base = pipeline_error(np.zeros(len(eval_keys)), np.inf)
results = [dict(name="baseline YOLO11n", tau=None, err=base[0], per_cam=base[1], hard=base[2])]
configs = [("rule", "edge", False), ("knn", "lbp", False), ("knn", "lbp", True),
           ("svm", "lbp", False), ("svm", "lbp", True), ("svm", "lbp+hog", False), ("svm", "lbp+hog", True)]
for kind, feat, use_pk in configs:
    if kind == "rule":                                     # กฎ classical ล้วน: ความหนาแน่นของขอบ ไม่มีการฝึก
        s = cnr["lbp"][:, 58].astype(np.float32); acc = {}; secs = 0.0
        name = "C0 rule: edge density >= tau (no training)"
    else:
        s, acc, secs = loco_scores(kind, feat, use_pk)
        name = f"{kind.upper()} {feat}{' +PKLot' if use_pk else ''}"
    se = s[eval_rows]
    tau = best_tau(se)
    err, per_cam, hard_err = pipeline_error(se, tau)
    results.append(dict(name=name, tau=tau, err=err, per_cam=per_cam, hard=hard_err,
                        slot_acc_heldout=acc, train_secs=round(secs, 1)))
    np.save(os.path.join(out_dir, f"loco_scores_{kind}_{feat}_{int(use_pk)}.npy"), s)
    print(f"{name:45s} tau={tau:.3f} tuning={err:.1f}% hard={hard_err:.1f}% {per_cam} "
          f"acc={ {k: round(v * 100, 1) for k, v in acc.items()} } ({secs:.0f}s)", flush=True)
print("baseline", base)
json.dump(results, open(os.path.join(out_dir, "loco_results.json"), "w"), indent=1)
