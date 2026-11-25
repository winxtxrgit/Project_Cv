"""Turn the machine box suggestions into a YOLO dataset the team can review, then fine-tune.

Path 1 of the guide ("ข้อมูลที่ label เอง") needs >= 300 hard images labelled by the team.
This script only prepares the work; it never marks a label as reviewed.

    python src/annotation_export.py suggest   # outputs/annotation/suggested/ (images + YOLO txt)
    # open suggested/ in a labelling tool (makesense.ai, CVAT, Label Studio, ...) and fix every box:
    #   add missed cars, delete false boxes, tighten boxes. Export YOLO txt files to
    #   data/labels_verified/<same file name>.txt  (class 0 = vehicle)
    python src/annotation_export.py dataset   # builds outputs/annotation/dataset.yaml from verified labels only

Validation images are whole days held out (not random frames), because frames from the same
day look almost identical and would make validation too easy.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil

from baseline_demo import DATA, ROOT
from evaluate import DEST

WORK = ROOT / "outputs/annotation"
VERIFIED = DATA / "labels_verified"


def day_of(image_id):
    """Date folder of a queue entry; the queue may use / or a backslash, depending on the OS."""
    return re.split(r"[\\/]", image_id)[-2]


def flat_name(image_id):
    return image_id.replace("/", "__").replace("\\", "__")


def suggest():
    source = DEST / "box_suggestions.jsonl"
    if not source.exists():
        raise SystemExit("Run src/review_samples.py and src/prepare_annotations.py first")
    folder = WORK / "suggested"
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for line in source.read_text().splitlines():
        item = json.loads(line)
        name = flat_name(item["image_id"])
        shutil.copyfile(DATA / item["image_id"], folder / name)
        w, h = item["width"], item["height"]
        rows = []
        for box in item["suggestions"]:
            if box["confidence"] < 0.15:  # very weak proposals only add clicking work
                continue
            x1, y1, x2, y2 = box["xyxy"]
            rows.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (folder / name).with_suffix(".txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        count += 1
    (folder / "classes.txt").write_text("vehicle\n")
    print(f"{count} images with suggested boxes in {folder}")


def dataset():
    labels = sorted(VERIFIED.glob("*.txt")) if VERIFIED.exists() else []
    queue = {flat_name(r["image_id"]): r for r in csv.DictReader((DEST / "annotation_queue.csv").open())}
    pairs = [(queue[p.with_suffix(".jpg").name], p) for p in labels if p.with_suffix(".jpg").name in queue]
    if len(pairs) < 300:
        raise SystemExit(f"Only {len(pairs)} verified label files in {VERIFIED}; the guide asks for >= 300")
    days = sorted({day_of(row["image_id"]) for row, _ in pairs})
    held = {d for d in days if hashlib.sha256(d.encode()).digest()[0] < 52}  # ~20% of days
    for part in ("train", "val"):
        for kind in ("images", "labels"):
            (WORK / "dataset" / part / kind).mkdir(parents=True, exist_ok=True)
    for row, label in pairs:
        part = "val" if day_of(row["image_id"]) in held else "train"
        name = flat_name(row["image_id"])
        shutil.copyfile(DATA / row["image_id"], WORK / "dataset" / part / "images" / name)
        shutil.copyfile(label, WORK / "dataset" / part / "labels" / label.name)
    (WORK / "dataset.yaml").write_text(
        f"path: {(WORK / 'dataset').as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: vehicle\n")
    print(f"{len(pairs)} verified images, validation days: {sorted(held)}")
    print("Fine-tune (Colab GPU or local):")
    print("  yolo detect train model=yolo26n.pt data=outputs/annotation/dataset.yaml imgsz=1280 epochs=50")
    print("Then copy runs/detect/train/weights/best.pt and rerun src/evaluate.py with MODEL pointing to it.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["suggest", "dataset"])
    {"suggest": suggest, "dataset": dataset}[parser.parse_args().stage]()
