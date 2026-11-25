"""Failure gallery for the final report: the images with the most wrong slots after improve.py test.

Each slot is drawn by outcome of the final system:
  green  = car, found        grey  = empty, said empty
  red    = car, MISSED (FN)  orange = empty, said car (FP)
Slots the final system fixed (wrong before, right now) get a thin white outline.

    python src/gallery.py            # outputs/evaluation/gallery_final/<split>_<rank>.jpg + index.csv
"""
import csv
from collections import defaultdict

import cv2
import numpy as np

from baseline_demo import DATA
from evaluate import DEST, read

COLOURS = {(1, 1): (60, 195, 65), (0, 0): (150, 150, 150), (1, 0): (40, 40, 230), (0, 1): (0, 150, 255)}


def main(per_split=4):
    target = DEST / "gallery_final"
    target.mkdir(exist_ok=True)
    index = []
    for split in ("team", "cnr", "cnr2"):
        file = DEST / f"{split}_improve_slots.csv"
        if not file.exists():
            continue
        images = defaultdict(dict)
        for row in csv.DictReader(file.open()):
            images[row["image_id"]][row["slot_id"]] = (int(row["ground_truth"]), int(row["locked_system"]),
                                                       int(row["final"]))
        ranked = sorted(images, key=lambda k: -sum(t != f for t, _, f in images[k].values()))
        for rank, image_id in enumerate(ranked[:per_split], 1):
            image, slots = read(DATA / image_id)
            outcome = images[image_id]
            for sid, points, _ in slots:
                if sid not in outcome:
                    continue
                truth, before, final = outcome[sid]
                polygon = np.asarray(points, np.int32)
                cv2.polylines(image, [polygon], True, COLOURS[(truth, final)], 2)
                if before != truth and final == truth:
                    cv2.polylines(image, [polygon], True, (255, 255, 255), 1)
            fn = sum(t and not f for t, _, f in outcome.values())
            fp = sum(f and not t for t, _, f in outcome.values())
            cv2.putText(image, f"{split} #{rank}  missed={fn}  false={fp}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
            cv2.putText(image, f"{split} #{rank}  missed={fn}  false={fp}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
            name = f"{split}_{rank}.jpg"
            cv2.imwrite(str(target / name), image)
            index.append([name, image_id, fn, fp])
    with (target / "index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "image_id", "missed_cars", "false_cars"])
        writer.writerows(index)
    print(f"{len(index)} gallery images in {target}")


if __name__ == "__main__":
    main()
