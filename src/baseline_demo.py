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
from functools import lru_cache
from unittest.mock import patch
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from ultralytics import solutions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODEL = str(ROOT / "yolo26n.pt")  # ParkingManagement's default model = the fixed baseline

PKLOT_IMAGE = DATA / "PKLot/PKLot/PKLot/UFPR04/Sunny/2012-12-07/2012-12-07_17_12_25.jpg"
CNR_IMAGE = DATA / "CNRPark-EXT/FULL_IMAGE_1000x750/SUNNY/2015-12-17/camera1/2015-12-17_0848.jpg"
CNR_ORIGINAL_WIDTH = 2592  # cameraN.csv boxes use the original 2592x1944 resolution


def pklot_slots(xml_path):
    """Return [(slot_id, polygon points, occupied)] from a PKLot XML file."""
    slots = []
    for space in ET.parse(xml_path).getroot().iter("space"):
        if space.get("occupied") is None:
            continue  # a few spaces have no label
        pts = [[int(p.get("x")), int(p.get("y"))] for p in space.findall("contour/*") if p.tag.lower() == "point"]
        slots.append((space.get("id"), pts, int(space.get("occupied"))))
    return slots


@lru_cache(maxsize=1)
def cnr_labels():
    labels = {}
    with open(DATA / "CNRPark-EXT/CNRPark+EXT.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["camera"], row["datetime"])
            labels.setdefault(key, {})[row["slot_id"]] = int(row["occupancy"])
    return labels


def cnr_key(image_path):
    camera = image_path.parent.name.removeprefix("camera")
    date, hhmm = image_path.stem.split("_")
    return camera.zfill(2), f"{date}_{hhmm[:2]}.{hhmm[2:]}"


def cnr_slots(image_path, width=None):
    """Return labelled regions at the image resolution."""
    key = cnr_key(image_path)
    camera = int(key[0])
    labels = cnr_labels().get(key, {})

    scale = (width or image_path_width(image_path)) / CNR_ORIGINAL_WIDTH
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


def centre_predictions(slots, boxes):
    centres = [(int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)) for b in boxes]
    predictions = []
    for _, points, _ in slots:
        polygon = np.asarray(points, np.int32)
        predictions.append(int(any(cv2.pointPolygonTest(polygon, c, False) >= 0 for c in centres)))
    return predictions


def run(name, image_path, slots, tracker):
    """tracker="tracktrack.yaml" is ParkingManagement's default (meant for video).
    On a single still photo the tracker has not confirmed any track yet, so most detections are dropped.
    tracker=None makes ParkingManagement use plain detection instead."""
    OUT.mkdir(exist_ok=True)
    json_file = OUT / f"{name}_regions.json"
    json_file.write_text(json.dumps([{"id": sid, "points": pts} for sid, pts, _ in slots]))

    im = cv2.imread(str(image_path))
    # This pinned release probes the GUI even when show=False.
    with patch("ultralytics.solutions.solutions.check_imshow", return_value=False):
        pm = solutions.ParkingManagement(model=MODEL, json_file=str(json_file), show=False, verbose=False, tracker=tracker)
    result = pm.process(im.copy())

    # Same rule as ParkingManagement: a slot is occupied if any detection's box centre is inside it.
    predictions = centre_predictions(slots, [pm.get_enclosing_box(box) for box in pm.boxes])
    if sum(predictions) != result.filled_slots:
        raise RuntimeError("Per-slot predictions disagree with ParkingManagement")
    mode = "track" if tracker else "detect"
    correct = sum(pred == occupied for pred, (_, _, occupied) in zip(predictions, slots))
    with (OUT / f"{name}_{mode}_slots.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "slot_id", "ground_truth", "prediction"])
        for (sid, _, occupied), pred in zip(slots, predictions):
            writer.writerow([image_path.relative_to(DATA), sid, occupied, pred])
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
