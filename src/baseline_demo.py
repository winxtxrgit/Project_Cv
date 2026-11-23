"""Run the fixed baseline (Ultralytics ParkingManagement) on one PKLot image and one CNRPark-EXT image.

Usage (from the Project_Cv folder):
    python src/baseline_demo.py

For each image it:
  1. turns the dataset's slot labels into the JSON regions ParkingManagement expects,
  2. runs ParkingManagement with its default model,
  3. compares each slot's predicted state with the label and prints per-slot accuracy,
  4. saves the annotated image to outputs/.
"""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from ultralytics import solutions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODEL = "yolo26n.pt"  # ParkingManagement's default model = the fixed baseline

PKLOT_IMAGE = DATA / "PKLot/PKLot/PKLot/UFPR04/Sunny/2012-12-07/2012-12-07_17_12_25.jpg"
CNR_IMAGE = DATA / "CNRPark-EXT/FULL_IMAGE_1000x750/SUNNY/2015-12-17/camera1/2015-12-17_0848.jpg"
CNR_ORIGINAL_WIDTH = 2592  # cameraN.csv boxes use the original 2592x1944 resolution


def pklot_slots(xml_path):
    """Return [(slot_id, polygon points, occupied)] from a PKLot XML file."""
    slots = []
    for space in ET.parse(xml_path).getroot().iter("space"):
        if space.get("occupied") is None:
            continue  # a few spaces have no label
        pts = [[int(p.get("x")), int(p.get("y"))] for p in space.find("contour").iter("point")]
        slots.append((space.get("id"), pts, int(space.get("occupied"))))
    return slots


def cnr_slots(image_path):
    """Return [(slot_id, polygon points, occupied)] for one CNR-EXT full image."""
    camera = image_path.parent.name.replace("camera", "")  # "1"
    date, hhmm = image_path.stem.split("_")  # "2015-12-17", "0848"
    stamp = f"{date}_{hhmm[:2]}.{hhmm[2:]}"  # "2015-12-17_08.48"

    labels = {}
    with open(DATA / "CNRPark-EXT/CNRPark+EXT.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["camera"] == f"0{camera}" and row["datetime"] == stamp:
                labels[row["slot_id"]] = int(row["occupancy"])

    scale = image_path_width(image_path) / CNR_ORIGINAL_WIDTH
    slots = []
    with open(DATA / f"CNRPark-EXT/camera{camera}.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["SlotId"] not in labels:
                continue  # only slots that have a label for this image
            x, y, w, h = (int(row[k]) * scale for k in ("X", "Y", "W", "H"))
            pts = [[int(x), int(y)], [int(x + w), int(y)], [int(x + w), int(y + h)], [int(x), int(y + h)]]
            slots.append((row["SlotId"], pts, labels[row["SlotId"]]))
    return slots


def image_path_width(path):
    return cv2.imread(str(path)).shape[1]


def run(name, image_path, slots, tracker):
    """tracker="tracktrack.yaml" is ParkingManagement's default (meant for video).
    On a single still photo the tracker has not confirmed any track yet, so most detections are dropped.
    tracker=None makes ParkingManagement use plain detection instead."""
    OUT.mkdir(exist_ok=True)
    json_file = OUT / f"{name}_regions.json"
    json_file.write_text(json.dumps([{"points": pts} for _, pts, _ in slots]))

    im = cv2.imread(str(image_path))
    pm = solutions.ParkingManagement(model=MODEL, json_file=str(json_file), show=False, verbose=False, tracker=tracker)
    result = pm.process(im.copy())

    # Same rule as ParkingManagement: a slot is occupied if any detection's box centre is inside it.
    centres = [(float(b[0] + b[2]) / 2, float(b[1] + b[3]) / 2) for b in map(pm.get_enclosing_box, pm.boxes)]
    correct = 0
    for _, pts, occupied in slots:
        poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        predicted = int(any(cv2.pointPolygonTest(poly, c, False) >= 0 for c in centres))
        correct += predicted == occupied

    mode = "track" if tracker else "detect"
    out_path = OUT / f"{name}_baseline_{mode}.jpg"
    cv2.imwrite(str(out_path), result.plot_im)
    truth_occupied = sum(o for _, _, o in slots)
    print(f"\n{name} [{mode}]: {image_path.relative_to(DATA)}")
    print(f"  detections: {len(pm.boxes)} ({[pm.model.names[int(c)] for c in pm.clss]})")
    print(f"  slots: {len(slots)} | truth occupied: {truth_occupied} | baseline occupied: {result.filled_slots}")
    print(f"  per-slot accuracy: {correct}/{len(slots)} = {correct / len(slots) * 100:.1f}%")
    print(f"  saved: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    for tracker in ("tracktrack.yaml", None):
        run("pklot", PKLOT_IMAGE, pklot_slots(PKLOT_IMAGE.with_suffix(".xml")), tracker)
        run("cnr", CNR_IMAGE, cnr_slots(CNR_IMAGE), tracker)
