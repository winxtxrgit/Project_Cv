"""Team 6 - hard set: the tuning pictures the baseline counts worst, at most 25 per camera.

The limit per camera keeps the set from being only cameras 4, 5 and 8.
Usage:  python make_hard_set.py tuning_list.txt gt_tuning.csv pred_tuning.csv hard
Writes  hard_list.txt and gt_hard.csv
"""
import csv
import sys

from make_gt import key_from_path

PER_CAMERA = 25


def load(path, column):
    return {r["item"]: int(r[column]) for r in csv.DictReader(open(path))}


def main(list_file, gt_file, pred_file, out):
    true, pred = load(gt_file, "true"), load(pred_file, "pred")
    paths = {key_from_path(p.strip()): p.strip() for p in open(list_file) if p.strip()}
    chosen = []
    for camera in sorted({k.split("_")[0] for k in paths}):
        wrong = [k for k in paths if k.startswith(camera + "_") and pred[k] != true[k]]
        wrong.sort(key=lambda k: (-abs(pred[k] - true[k]), k))
        chosen += wrong[:PER_CAMERA]
        print(f"{camera}: baseline wrong in {len(wrong)} pictures, kept {len(wrong[:PER_CAMERA])}")
    with open(out + "_list.txt", "w") as f:
        f.writelines(paths[k] + "\n" for k in chosen)
    with open("gt_" + out + ".csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "true"])
        writer.writerows([k, true[k]] for k in chosen)
    print(f"{len(chosen)} pictures -> {out}_list.txt, gt_{out}.csv")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:5])
