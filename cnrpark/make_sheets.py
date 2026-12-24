"""Team 6 - cut every wrong slot in failures/review.csv out of its picture and put them on sheets.

The number on each crop is the row number in review.csv (2 = first slot, as in Excel / Numbers).
Usage:  python make_sheets.py DATA_FOLDER tuning_list.txt failures
"""
import csv
import os
import sys

import cv2
import numpy as np

from make_gt import key_from_path
from run_baseline import load_slots

COLUMNS, ROWS, SIZE, BAR = 8, 5, 230, 28


def main(root, list_file, folder):
    paths = {key_from_path(p.strip()): p.strip() for p in open(list_file) if p.strip()}
    tiles = []
    for number, r in enumerate(csv.DictReader(open(os.path.join(folder, "review.csv"))), 2):
        key = r["picture"][3:-4]                                   # "01_camera8_....jpg" -> key
        image = cv2.imread(os.path.join(root, paths[key]))
        slots = {s[0]: s[1:] for s in load_slots(root, int(key.split("_")[0][6:]))}
        x, y, w, h = slots[int(r["slot_id"])]
        side = max(w, h) * 1.7                                     # some surroundings help
        left, top = x + w / 2 - side / 2, y + h / 2 - side / 2
        scale = SIZE / side
        move = np.float32([[scale, 0, -left * scale], [0, scale, -top * scale]])
        crop = cv2.warpAffine(image, move, (SIZE, SIZE), flags=cv2.INTER_CUBIC)
        a = (int((x - left) * scale), int((y - top) * scale))
        b = (int((x + w - left) * scale), int((y + h - top) * scale))
        cv2.rectangle(crop, a, b, (255, 0, 255) if r["hint"] != "false_car" else (0, 140, 255), 1)
        bar = np.zeros((BAR, SIZE, 3), np.uint8)
        text = f"{number}: {r['picture'][:2]} cam{key[6]} s{r['slot_id']}"
        cv2.putText(bar, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, crop]))
    per = COLUMNS * ROWS
    blank = np.zeros_like(tiles[0])
    for n in range(0, len(tiles), per):
        page = tiles[n:n + per]
        page += [blank] * (per - len(page))
        sheet = np.vstack([np.hstack(page[i:i + COLUMNS]) for i in range(0, per, COLUMNS)])
        cv2.imwrite(os.path.join(folder, f"sheet_{n // per + 1:02d}.jpg"), sheet)
    print(f"{len(tiles)} wrong slots on {-(-len(tiles) // per)} sheets in {folder}/")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
