"""Team 6 - Final Improved Parking Occupancy System (CLI Runner).

Drop-in compatible with run_baseline.py and score.py (including Demo Day hidden test set!).
Uses the exact same processing module (`src/parking_system.py`) as the Gradio web app (`app.py`).
NEVER reads any label file (CNRPark+EXT.csv) at runtime.

Usage:
    python run_system.py DATA_FOLDER test_list.txt pred_test.csv
    python run_system.py DATA_FOLDER test_list.txt pred_test.csv --mode final
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.parking_system import ParkingDetector, load_slots_from_csv


def main():
    parser = argparse.ArgumentParser(description="Team 6 - Improved Parking Slot Counter (CPU)")
    parser.add_argument("data_folder", help="Folder holding camera1.csv..camera9.csv and FULL_IMAGE_1000x750/")
    parser.add_argument("list_file", help="Text file listing relative image paths (e.g. test_list.txt)")
    parser.add_argument("out_file", help="Output CSV file (columns: item,pred)")
    parser.add_argument("--mode", default="final", choices=ParkingDetector.VALID_MODES,
                        help="Processing mode (default: final)")
    args = parser.parse_args()

    detector = ParkingDetector(mode=args.mode, device="cpu")
    with open(args.list_file, encoding="utf-8") as fh:
        paths = [line.strip() for line in fh if line.strip()]

    slots_cache = {}
    rows = []
    t0 = time.perf_counter()

    for rel_path in paths:
        norm = rel_path.replace("\\", "/")
        cam_folder = norm.split("/")[-2]
        name = os.path.splitext(os.path.basename(norm))[0]
        cam = int(cam_folder.replace("camera", ""))

        img_path = os.path.join(args.data_folder, rel_path)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        h, w = img.shape[:2]
        cache_key = (cam, w, h)
        if cache_key not in slots_cache:
            slots_cache[cache_key] = load_slots_from_csv(
                os.path.join(args.data_folder, f"camera{cam}.csv"), img_w=w, img_h=h
            )

        free_slots = detector.count_free(img, slots_cache[cache_key])
        rows.append([f"{cam_folder}_{name}", free_slots])

    elapsed = time.perf_counter() - t0
    out_dir = os.path.dirname(os.path.abspath(args.out_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_file, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)

    sec_per_img = elapsed / max(1, len(rows))
    print(
        f"[{args.mode}] {len(rows)} pictures -> {args.out_file}   "
        f"{sec_per_img * 1000:.0f} ms per picture   ({1.0 / sec_per_img:.1f} FPS)"
    )


if __name__ == "__main__":
    main()
