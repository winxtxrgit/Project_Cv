"""Team 6 - SCORE (fixed: everybody uses this same file).

error % = (sum over all pictures of |pred - true|) / (sum over all pictures of true)   (true = number of FREE slots) x 100
target  = baseline error x 0.6   (40 % less error)

Usage:  python score.py gt.csv pred.csv
"""
import sys, csv
from collections import defaultdict

def load(path, col):
    return {r["item"]: int(r[col]) for r in csv.DictReader(open(path))}

if len(sys.argv) < 3: sys.exit(__doc__)
gt, pred = load(sys.argv[1], "true"), load(sys.argv[2], "pred")
missing = [k for k in gt if k not in pred]
if missing: sys.exit(f"pred file is missing {len(missing)} pictures, for example {missing[:3]}")
by_video = defaultdict(lambda: [0, 0, 0])            # frames, true total, |pred-true| total
for k in gt:
    v = by_video[k.split("_")[0]]; v[0] += 1; v[1] += gt[k]; v[2] += abs(pred[k] - gt[k])
for name, (n, t, e) in sorted(by_video.items()):
    print(f"{name}: {n} pictures, true {t}, |pred-true| {e}, error {100*e/t:.1f} %")
T = sum(v[1] for v in by_video.values()); E = sum(v[2] for v in by_video.values())
print(f"ALL  : {len(gt)} pictures, true {T}, |pred-true| {E}, ERROR {100*E/T:.1f} %  (if this is your baseline: TARGET {60*E/T:.1f} %)")
