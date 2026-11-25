"""Run development first, then the locked tests on PKLot and CNRPark-EXT."""
import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict

import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from ultralytics import YOLO

from baseline_demo import DATA, OUT, MODEL, centre_predictions, cnr_key, cnr_labels, cnr_slots, pklot_slots
from parking import match_slots, texture_features, vehicle_boxes

PK = DATA / "PKLot/PKLot/PKLot"
CNR = DATA / "CNRPark-EXT/FULL_IMAGE_1000x750"
DEST = OUT / "evaluation"
# Choose an equal number of images per weather (and camera on CNR).
SPLITS = {"train": ("UFPR04", 32), "dev": ("UFPR05", 12), "team": ("PUCPR", 34)}


def sample(split):
    groups = defaultdict(list)
    if split == "cnr":
        for p in CNR.rglob("*.jpg"):
            if cnr_key(p) in cnr_labels():
                groups[(p.parts[-4], p.parent.name)].append(p)
        count = 4
    else:
        lot, count = SPLITS[split]
        for p in (PK / lot).rglob("*.jpg"):
            if p.with_suffix(".xml").exists():
                groups[p.parts[-3]].append(p)
    selected = []
    for group in sorted(groups):
        ranked = sorted(groups[group], key=lambda p: hashlib.sha256(
            p.relative_to(DATA).as_posix().encode()).digest())
        selected.extend(ranked[:count])
    if not selected:
        raise ValueError(f"No images available for {split}")
    return selected


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    slots = cnr_slots(path, image.shape[1]) if path.is_relative_to(CNR) else pklot_slots(path.with_suffix(".xml"))
    if not slots:
        raise ValueError(f"No labelled slots: {path}")
    return image, slots


def train():
    features, labels = [], []
    for path in sample("train"):
        image, slots = read(path)
        features.extend(texture_features(image, slots))
        labels.extend(s[2] for s in slots)
    np.savez_compressed(DEST / "texture.npz", features=features, labels=labels)


def load_texture():
    with np.load(DEST / "texture.npz") as data:
        return KNeighborsClassifier(n_neighbors=7, weights="distance", algorithm="kd_tree").fit(
            data["features"], data["labels"])


def metrics(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp = int(sum(y & p)), int(sum(~y & p))
    fn, tn = int(sum(y & ~p)), int(sum(~y & ~p))
    return dict(slots=len(y), accuracy=(tp + tn) / len(y), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), fp=fp, fn=fn, tp=tp, tn=tn)


def method_name(config):
    return "-".join(str(value) for value in config)


def evaluate(split, model, texture, candidates):
    paths = sample(split)
    truth, predictions = [], defaultdict(list)
    with (DEST / f"{split}_slots.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        names = ["detect640", "lbp"] + [method_name(c) for c in candidates]
        writer.writerow(["image_id", "slot_id", "ground_truth", *names])
        for path in paths:
            image, slots = read(path)
            baseline = model.predict(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
            outputs = {"detect640": centre_predictions(slots, baseline.boxes.xyxy.cpu().numpy()),
                       "lbp": texture.predict(texture_features(image, slots))}
            for size in sorted({c[0] for c in candidates}):
                boxes = vehicle_boxes(model, image, size)
                for config in (c for c in candidates if c[0] == size):
                    _, conf, overlap = config
                    outputs[method_name(config)] = match_slots(slots, boxes, conf, overlap)
            truth.extend(slot[2] for slot in slots)
            for name, values in outputs.items():
                predictions[name].extend(values)
            for i, (sid, _, occupied) in enumerate(slots):
                writer.writerow([path.relative_to(DATA), sid, occupied, *(int(outputs[n][i]) for n in names)])
    scores = {n: metrics(truth, p) for n, p in predictions.items()}
    report = dict(images=len(paths), scores=scores)
    (DEST / f"{split}.json").write_text(json.dumps(report, indent=2))
    return scores


def predict(image, slots, model, texture, config):
    if config == "lbp":
        return texture.predict(texture_features(image, slots))
    if config == "detect640":
        boxes = model.predict(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes
        return centre_predictions(slots, boxes.xyxy.cpu().numpy())
    size, conf, overlap = config
    return match_slots(slots, vehicle_boxes(model, image, size), conf, overlap)


def main(stage):
    DEST.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL)
    if stage == "dev":
        train()
        candidates = [(size, conf, overlap) for size in (640, 1280, 1600)
                      for conf in (0.04, 0.08, 0.2) for overlap in (0.12, 0.18, 0.32, 0.46)]
        scores = evaluate("dev", model, load_texture(), candidates)
        best = max(scores, key=lambda n: scores[n]["accuracy"])
        config = next((c for c in candidates if method_name(c) == best), best)
        (DEST / "locked.json").write_text(json.dumps(config))
        print("Selected on UFPR05", config, scores[best], flush=True)
        return
    config = json.loads((DEST / "locked.json").read_text())
    texture = load_texture()
    if stage == "speed":
        frames = [read(p) for p in sample("team")[::5]]
        trials = {}
        for method in ["detect640", "lbp", config]:
            predict(*frames[0], model, texture, method)
            rates = []
            for _ in range(3):
                start = time.perf_counter()
                for image, slots in frames:
                    predict(image, slots, model, texture, method)
                rates.append(len(frames) / (time.perf_counter() - start))
            trials[str(method)] = {"fps": rates, "median_fps": statistics.median(rates),
                                   "images_per_trial": len(frames)}
        (DEST / "speed_trials.json").write_text(json.dumps(trials, indent=2))
        print(trials)
        return
    for split in ("team", "cnr"):
        scores = evaluate(split, model, texture, [config] if isinstance(config, list) else [])
        print(split, scores, flush=True)
    # Warm inference and slot decisions only, using decoded frames on CPU.
    frames = [read(p) for p in sample("team")[::5]]
    predict(*frames[0], model, texture, config)
    start = time.perf_counter()
    for image, slots in frames:
        predict(image, slots, model, texture, config)
    fps = len(frames) / (time.perf_counter() - start)
    (DEST / "speed.json").write_text(json.dumps({"frames":len(frames),"cpu_fps":fps}))
    print("CPU FPS", fps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "test", "speed"])
    main(parser.parse_args().stage)
