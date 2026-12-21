# train_final.py : ฝึกตัวจำแนกตัวจริงของวิธี C ด้วยกล้อง 2, 3, 4, 5, 8, 9 ทั้งหมด (offline ครั้งเดียว)
# ค่า tau มาจาก evaluate_loco.py (leave-one-camera-out) ไม่ได้เลือกจากกล้อง 1, 6, 7
# วิธีใช้: python train_final.py CACHE_DIR TAU OUT_MODEL
import sys, numpy as np, joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

cache, tau, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
d = np.load(cache + "/cnr_tuning_cams.npz")
assert set(np.unique(d["cam"])) == {2, 3, 4, 5, 8, 9}        # กันพลาด: ต้องไม่มีกล้อง 1, 6, 7
X = np.hstack([d["lbp"], d["hog"]])                          # LBP 60 ค่า + HOG 324 ค่า
clf = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=5000)).fit(X, d["y"])
joblib.dump({"clf": clf, "tau": tau, "features": "lbp+hog"}, out)
print("trained on", len(d["y"]), "slot patches, tau", tau, "->", out)
