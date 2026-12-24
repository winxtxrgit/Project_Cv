"""Team 6 - make the ground truth: how many FREE slots does each picture really have?

Usage:  python make_gt.py DATA_FOLDER test_list.txt gt_test.csv
"""
import csv
import os
import sys


# Step 1: the list and the CSV name the same picture differently, so turn both into one key.
def key_from_path(path):
    # "FULL_IMAGE_1000x750/SUNNY/2015-12-17/camera5/2015-12-17_1656.jpg" -> "camera5_2015-12-17_1656"
    parts = path.split("/")
    camera = parts[-2]
    name = parts[-1]
    return camera + "_" + name.replace(".jpg", "")


def key_from_row(row):
    # camera "05", datetime "2015-12-17_16.56" -> "camera5_2015-12-17_1656"
    number = int(row["camera"])
    time = row["datetime"].replace(".", "")
    return f"camera{number}_{time}"


# Step 2: one CSV row = one slot in one picture. Count the rows with occupancy 0 (free).
def count_free(label_file):
    free = {}
    with open(label_file) as f:
        for row in csv.DictReader(f):
            if row["camera"] in ("A", "B"):     # old CNRPark cameras, not used here
                continue
            key = key_from_row(row)
            if key not in free:                 # a full lot must still be stored, as 0
                free[key] = 0
            if row["occupancy"] == "0":
                free[key] += 1
    return free


# Step 3: write one "item,true" line for every picture in the list.
def main(data_folder, list_file, out_file):
    free = count_free(os.path.join(data_folder, "CNRPark+EXT.csv"))
    with open(list_file) as f:
        keys = [key_from_path(line.strip()) for line in f if line.strip()]

    missing = [k for k in keys if k not in free]
    if missing:                                 # no label is not the same as "0 free slots"
        sys.exit(f"{len(missing)} pictures have no label, for example {missing[:3]}")

    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "true"])
        for k in keys:
            writer.writerow([k, free[k]])

    # Step 4: compare with the guide -> test: 152 pictures, 2944 / tuning: 305 pictures, 4441
    print(f"{len(keys)} pictures -> {out_file}   free slots in total: {sum(free[k] for k in keys)}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
