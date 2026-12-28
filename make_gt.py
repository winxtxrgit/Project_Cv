"""Team 6 - Generate ground-truth free-slot counts from CNRPark+EXT.csv.

Usage:
    python make_gt.py DATA_FOLDER list_file.txt out_gt.csv

Example:
    python make_gt.py data/CNRPark-EXT test_list.txt gt_test.csv
    python make_gt.py data/CNRPark-EXT tuning_list.txt gt_tuning.csv

Counting rule (per Team6_Project_Guide_TH.pdf, Section 4):
  - Skip old CNRPark cameras ("A", "B"); keep only numeric CNR-EXT cameras (01..09).
  - Match folder "camera5" -> csv camera "05", and filename "2015-12-17_1656.jpg"
    -> csv datetime "2015-12-17_16.56".
  - Ground truth for one image = number of rows in CNRPark+EXT.csv for that
    (camera, datetime) with occupancy == 0 (FREE).
  - Output columns: item,true   e.g. camera1_2015-11-12_0709,31
"""

import csv
import os
import sys
from collections import defaultdict


def parse_image_key(rel_path: str):
    """Extract (item_name, csv_camera, csv_datetime) from a relative image path."""
    parts = rel_path.replace("\\", "/").strip().split("/")
    cam_folder = parts[-2]                      # e.g. camera5
    stem = os.path.splitext(parts[-1])[0]       # e.g. 2015-12-17_1656
    cam_num = cam_folder.replace("camera", "")
    csv_cam = cam_num.zfill(2)                  # e.g. 05
    date_part, hhmm = stem.split("_")
    csv_dt = f"{date_part}_{hhmm[:2]}.{hhmm[2:]}"
    item = f"{cam_folder}_{stem}"
    return item, csv_cam, csv_dt


def load_free_counts(csv_path: str):
    """Load {(camera, datetime): (free_count, total_slots)} from CNRPark+EXT.csv."""
    counts = defaultdict(lambda: [0, 0])
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cam = row["camera"].strip()
            if not cam.isdigit():
                continue  # Skip old CNRPark cameras A, B
            key = (cam.zfill(2), row["datetime"].strip())
            counts[key][1] += 1
            if int(row["occupancy"]) == 0:
                counts[key][0] += 1
    return counts


def main(data_folder: str, list_file: str, out_file: str):
    labels_csv = os.path.join(data_folder, "CNRPark+EXT.csv")
    if not os.path.isfile(labels_csv):
        sys.exit(f"Error: label file not found: {labels_csv}")

    counts = load_free_counts(labels_csv)
    with open(list_file, encoding="utf-8") as fh:
        paths = [line.strip() for line in fh if line.strip()]

    rows = []
    missing = []
    total_free = 0
    total_slots = 0
    for rel_path in paths:
        item, csv_cam, csv_dt = parse_image_key(rel_path)
        key = (csv_cam, csv_dt)
        if key not in counts:
            missing.append((rel_path, key))
            continue
        free, n_slots = counts[key]
        rows.append((item, free))
        total_free += free
        total_slots += n_slots

    if missing:
        sys.exit(
            f"Error: {len(missing)} image(s) have no labels in CNRPark+EXT.csv, "
            f"e.g. {missing[:3]}"
        )

    out_dir = os.path.dirname(os.path.abspath(out_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_file, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item", "true"])
        writer.writerows(rows)

    print(
        f"Wrote {len(rows)} rows -> {out_file} | "
        f"total free slots = {total_free:,} (total labelled slots = {total_slots:,})"
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
