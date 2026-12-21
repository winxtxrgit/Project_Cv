# scratch check only (not the team's make_gt.py)
import sys, csv, os
from collections import Counter
data, lst, out = sys.argv[1:4]
free = Counter(); seen=set()
for r in csv.DictReader(open(os.path.join(data, "CNRPark+EXT.csv"))):
    c = r["camera"]
    if not c.isdigit(): continue
    key = f"camera{int(c)}_{r['datetime'].replace('.', '')}"
    seen.add(key)
    if r["occupancy"] == "0": free[key] += 1
items = []
for l in open(lst):
    l = l.strip()
    if not l: continue
    items.append(f"{l.split('/')[-2]}_{os.path.basename(l)[:-4]}")
miss = [i for i in items if i not in seen]
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["item", "true"]); [w.writerow([i, free[i]]) for i in items]
print(len(items), "items, missing labels:", len(miss), "total free:", sum(free[i] for i in items))
