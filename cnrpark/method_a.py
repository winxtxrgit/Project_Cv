"""Team 6 - method A: YOLO11n settings (input size and confidence). The slot rule stays the baseline's.

  python method_a.py detect DATA_FOLDER tuning_list.txt 1280   # slow part, saves boxes in boxes/
  python method_a.py report DATA_FOLDER tuning_list.txt gt_tuning.csv 640 960 1280 1600
  python method_a.py speed  DATA_FOLDER tuning_list.txt 640 960 1280 1600
  python method_a.py predict DATA_FOLDER test_list.txt SIZE CONF pred_test_a.csv
"""
import csv
import os
import statistics
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

from make_gt import key_from_path
from run_baseline import VEHICLES, load_slots

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo11n.pt")
LOW = 0.01                                   # keep weak boxes, choose the threshold later
CONFS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.35]


def read_list(list_file):
    paths = [p.strip() for p in open(list_file) if p.strip()]
    return paths or sys.exit(f"no pictures in {list_file}")


def open_picture(file):
    """Read one picture as 1000x750, the size the slot boxes are made for. Used by scoring and by the app.
    A wrong file must give an error, never a count: YOLO given nothing would count its own sample pictures."""
    try:
        data = np.fromfile(file, np.uint8)
    except OSError:
        raise ValueError(f"cannot open picture: {file}") from None
    raw = data.tobytes()
    if raw[:2] == b"\xff\xd8" and b"\xff\xd9" not in raw[-4096:]:
        raise ValueError(f"picture is cut off (half downloaded?): {file}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
    if image is None:
        raise ValueError(f"not a picture: {file}")
    h, w = image.shape[:2]
    if abs(w / h - 4 / 3) > 0.01:
        raise ValueError(f"picture must be 4:3 like the cameras, this one is {w}x{h}: {file}")
    return image if (w, h) == (1000, 750) else cv2.resize(image, (1000, 750), interpolation=cv2.INTER_AREA)


def read_image(root, path):
    try:
        return open_picture(os.path.join(root, path))
    except ValueError as problem:
        sys.exit(str(problem))


def box_file(list_file, size):
    return os.path.join("boxes", f"{os.path.basename(list_file)[:-4]}_{size}.npz")


def detect(model, image, size, conf):
    return model(image, classes=VEHICLES, imgsz=size, conf=conf, device="cpu", verbose=False)[0].boxes.data.cpu().numpy()


def count_free(slots, boxes):
    """Exactly the baseline rule: busy if the centre of a box is inside the slot."""
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return sum(not np.any((cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)) for _, x, y, w, h in slots)


def slots_of(root, paths):
    cams = {p.split("/")[-2] for p in paths}
    return {c: load_slots(root, int(c.replace("camera", ""))) for c in cams}


def run_detect(root, list_file, size):
    os.makedirs("boxes", exist_ok=True)
    model = YOLO(MODEL)
    out = {key_from_path(p): detect(model, read_image(root, p), int(size), LOW) for p in read_list(list_file)}
    np.savez_compressed(box_file(list_file, size), **out)
    print(f"size {size}: {len(out)} pictures saved")


def report(root, list_file, gt_file, sizes):
    paths = read_list(list_file)
    slots = slots_of(root, paths)
    true = {r["item"]: int(r["true"]) for r in csv.DictReader(open(gt_file))}
    keys = [key_from_path(p) for p in paths]
    cams = sorted(slots)
    print("size  conf  error%  " + "  ".join(c[-1:].rjust(5) for c in cams) + "   too many / too few free")
    for size in sizes:
        saved = np.load(box_file(list_file, size))
        boxes = {k: saved[k] for k in keys}
        for conf in CONFS:
            diff = {k: count_free(slots[k.split("_")[0]], boxes[k][boxes[k][:, 4] >= conf]) - true[k] for k in keys}

            def error(some):
                return 100 * sum(abs(diff[k]) for k in some) / sum(true[k] for k in some)
            per = "  ".join(f"{error([k for k in keys if k.startswith(c + '_')]):5.1f}" for c in cams)
            over, under = sum(max(d, 0) for d in diff.values()), sum(max(-d, 0) for d in diff.values())
            print(f"{size:>4}  {conf:.2f}  {error(keys):6.1f}  {per}   {over} / {under}")


def speed(root, list_file, sizes):
    images = [read_image(root, p) for p in read_list(list_file)[::15]]
    model = YOLO(MODEL)
    for size in sizes:
        detect(model, images[0], int(size), 0.25)                # warm-up
        times = []
        for image in images:
            start = time.perf_counter()
            detect(model, image, int(size), 0.25)
            times.append(time.perf_counter() - start)
        print(f"size {size}: median {1000 * statistics.median(times):.0f} ms = {1 / statistics.median(times):.1f} FPS")


def predict(root, list_file, size, conf, out_file):
    paths, model = read_list(list_file), YOLO(MODEL)
    slots = slots_of(root, paths)
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        for p in paths:
            boxes = detect(model, read_image(root, p), int(size), float(conf))
            writer.writerow([key_from_path(p), count_free(slots[p.split("/")[-2]], boxes)])
    print(f"{len(paths)} pictures -> {out_file}")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    stage, root, list_file, *rest = sys.argv[1:]
    if stage == "detect":
        run_detect(root, list_file, rest[0])
    elif stage == "report":
        report(root, list_file, rest[0], rest[1:])
    elif stage == "speed":
        speed(root, list_file, rest)
    elif stage == "predict":
        predict(root, list_file, *rest)
    else:
        sys.exit(__doc__)
