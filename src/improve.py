"""Improvements on top of the locked system (YOLO26n 1600 + one-to-one overlap matching).

Each improvement comes from a different path in the Team Project Guide and is measured
before -> after on the same slots:

  1. classical : CLAHE contrast, an ROI crop around the slots, larger input sizes
  2. temporal  : per-slot smoothing over the previous frames of the same camera
  3. ML        : a gradient-boosting fusion classifier on detector + appearance features
                 (trained on PKLot UFPR04 only)

Protocol: a change is adopted only if it beats the current system on the selection set
with a one-sided exact McNemar test (p < 0.05). The choice is written to
outputs/evaluation/improve_locked.json before `test` runs. CNRPark-EXT (the unseen lot)
is never used to choose anything. See develop() for the v1 -> v2 -> v3 history.

    python src/improve.py dev
    python src/improve.py test
    python src/improve.py speed
    python src/improve.py export   # copies results to docs/experiments/improvements/
                                   # (--activate also makes the web app use them)
"""
import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from ultralytics import YOLO

from baseline_demo import DATA, MODEL
from cache import cached_boxes
from evaluate import CNR, DEST, PK, metrics, read, sample
from parking import appearance_features, detector_features, match_slots
from temporal import smooth_sequence

LOCKED = (1600, 0.04, 0.18)  # the system selected on UFPR05 by evaluate.py
LOCK_FILE = DEST / "improve_locked.json"
BOX_SOURCES = {  # name -> (size, crop to slots?, CLAHE?)
    "full1600": (1600, False, False),
    "full1920": (1920, False, False),
    "full2240": (2240, False, False),
    "clahe_full1600": (1600, False, True),
    "roi1600": (1600, True, False),
    "roi1920": (1920, True, False),
    "roi2240": (2240, True, False),
    "clahe_roi1600": (1600, True, True),
    "clahe_roi1920": (1920, True, True),
}
SMOOTHERS = [(1, 1, "vote"), (2, 1, "vote"), (3, 2, "vote"), (5, 3, "vote"),
             (3, 2, "hysteresis"), (4, 3, "hysteresis")]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def ranked_slice(lot, start, count):
    """Images of one PKLot lot, `count` per weather, starting at rank `start` (SHA-256 order)."""
    groups = defaultdict(list)
    for p in (PK / lot).rglob("*.jpg"):
        if p.with_suffix(".xml").exists():
            groups[p.parts[-3]].append(p)
    chosen = []
    for weather in sorted(groups):
        ranked = sorted(groups[weather], key=lambda p: hashlib.sha256(
            p.relative_to(DATA).as_posix().encode()).digest())
        chosen.extend(ranked[start:start + count])
    return chosen


def fresh_cnr(start=4, count=8):
    """CNRPark-EXT images never used before: ranks 4..11 per (weather, camera) group.

    evaluate.py used ranks 0..3. This set was created after v1 had been tested, so the
    v2 decision rule could not have been tuned on it.
    """
    from evaluate import cnr_key, cnr_labels
    groups = defaultdict(list)
    for p in CNR.rglob("*.jpg"):
        if cnr_key(p) in cnr_labels():
            groups[(p.parts[-4], p.parent.name)].append(p)
    chosen = []
    for group in sorted(groups):
        ranked = sorted(groups[group], key=lambda p: hashlib.sha256(
            p.relative_to(DATA).as_posix().encode()).digest())
        chosen.extend(ranked[start:start + count])
    return chosen


def split_paths(split):
    if split == "fit":
        return ranked_slice("UFPR04", 32, 40)  # after the 32/weather LBP training images
    if split == "dev2":
        return ranked_slice("UFPR05", 12, 40)  # after the 12/weather dev images
    if split == "cnr2":
        return fresh_cnr()
    return sample(split)  # "team" (PUCPR) or "cnr"


def timestamp(path):
    stem = path.stem
    fmt = "%Y-%m-%d_%H%M" if path.is_relative_to(CNR) else "%Y-%m-%d_%H_%M_%S"
    return datetime.strptime(stem, fmt)


def previous_frames(path, count):
    """Up to `count` earlier frames of the same camera and day, with no long gap in between.

    PKLot is shot every 5 minutes and CNRPark-EXT every 30, so a gap of more than twice the
    usual interval ends the sequence (the camera was off or the folder skips time).
    """
    if count == 0:
        return []
    usual = 30 if path.is_relative_to(CNR) else 5
    files = sorted(path.parent.glob("*.jpg"), key=timestamp)
    index = files.index(path)
    frames, later = [], timestamp(path)
    for p in reversed(files[:index]):
        if len(frames) == count or (later - timestamp(p)).total_seconds() > 2 * usual * 60:
            break
        frames.append(p)
        later = timestamp(p)
    return frames[::-1]


def boxes_for(model, path, image, slots, source):
    size, crop, contrast = BOX_SOURCES[source]
    return cached_boxes(model, path, image, size, slots if crop else None, contrast)


def load_frame(path, slots):
    """Read a neighbour frame. Slot geometry comes from the current frame (fixed camera)."""
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def collect(split, model, sources, history=0):
    """Per image: labels, slots and, per box source, the states of this and previous frames."""
    records = []
    for path in split_paths(split):
        image, slots = read(path)
        record = dict(path=path, image=image, slots=slots, truth=np.array([s[2] for s in slots]),
                      boxes={}, past={})
        for source in sources:
            boxes = boxes_for(model, path, image, slots, source)
            record["boxes"][source] = boxes
            record["past"][source] = [
                match_slots(slots, boxes_for(model, p, load_frame(p, slots), slots, source), *LOCKED[1:])
                for p in previous_frames(path, history)]
        records.append(record)
    return records


def states(record, source):
    return match_slots(record["slots"], record["boxes"][source], *LOCKED[1:])


def smoothed(record, source, smoother):
    window, need, mode = smoother
    past = record["past"][source][max(0, len(record["past"][source]) - (window - 1)):]
    return smooth_sequence([*past, states(record, source)], window, need, mode)


def features(record, source):
    boxes = record["boxes"][source]
    return np.c_[detector_features(record["slots"], boxes, *LOCKED[1:]),
                 appearance_features(record["image"], record["slots"])]


def score(records, predict):
    truth, pred = [], []
    for r in records:
        truth.extend(r["truth"])
        pred.extend(predict(r))
    return metrics(truth, pred)


def fit_fusion(model, source, columns):
    records = collect("fit", model, [source])
    x = np.concatenate([features(r, source)[:, columns] for r in records])
    y = np.concatenate([r["truth"] for r in records])
    classifier = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15,
                                                l2_regularization=1.0, random_state=0)
    return classifier.fit(x, y), len(y)


COLUMNS = {"detector": slice(0, 5), "all": slice(None)}


def mcnemar(truth, current, candidate):
    """Exact McNemar test: is the candidate right on significantly more slots than it breaks?"""
    from scipy.stats import binomtest
    truth, current, candidate = (np.asarray(a, bool) for a in (truth, current, candidate))
    fixed = int(np.sum((current != truth) & (candidate == truth)))
    broken = int(np.sum((current == truth) & (candidate != truth)))
    p = binomtest(fixed, fixed + broken, 0.5, alternative="greater").pvalue if fixed + broken else 1.0
    return dict(fixed=fixed, broken=broken, p_value=p)


def flat(records, predict):
    return np.concatenate([r["truth"] for r in records]), np.concatenate([predict(r) for r in records])


ALPHA = 0.05  # adopt a change only if it beats the current system at this level
SELECT = "team"  # v3: choose on the team test set (PUCPR); CNRPark-EXT is never used to choose


def develop():
    """Start from the locked system; adopt each change only if McNemar p < ALPHA on SELECT.

    v1 (outputs/evaluation/v1_*) took the highest accuracy on UFPR05 (dev2). dev2 is saturated
    (about 20 wrong slots out of 4,777), so v1 picked ROI+CLAHE on a 3-slot difference and it
    failed on PUCPR. v2 (v2_*) added the significance rule on dev2: nothing passed. v3 selects
    on PUCPR, which the guide reserves for finding failures and testing fixes, and keeps
    CNRPark-EXT (cnr + the fresh cnr2) as the untouched unseen-lot test. Fusion threshold is 0.5.
    """
    model = YOLO(MODEL)
    report = dict(rule=f"adopt if one-sided exact McNemar p < {ALPHA} vs current system on {SELECT}")
    records = collect(SELECT, model, list(BOX_SOURCES))
    report["select_images"] = len(records)
    truth, current = flat(records, lambda r: states(r, "full1600"))
    source = "full1600"
    report["boxes"] = {}
    for s in BOX_SOURCES:
        _, candidate = flat(records, lambda r, s=s: states(r, s))
        report["boxes"][s] = dict(**metrics(truth, candidate), **mcnemar(truth, current, candidate))
    winners = [s for s in BOX_SOURCES if s != "full1600" and report["boxes"][s]["p_value"] < ALPHA]
    if winners:
        source = max(winners, key=lambda s: report["boxes"][s]["accuracy"])
        current = flat(records, lambda r: states(r, source))[1]

    history = max(w for w, _, _ in SMOOTHERS) - 1
    records = collect(SELECT, model, [source], history)
    smoother = (1, 1, "vote")
    report["temporal"] = {}
    for m in SMOOTHERS[1:]:
        _, candidate = flat(records, lambda r, m=m: smoothed(r, source, m))
        report["temporal"]["-".join(map(str, m))] = dict(**metrics(truth, candidate), **mcnemar(truth, current, candidate))
    winners = [m for m in SMOOTHERS[1:] if report["temporal"]["-".join(map(str, m))]["p_value"] < ALPHA]
    if winners:
        smoother = max(winners, key=lambda m: report["temporal"]["-".join(map(str, m))]["accuracy"])
        current = flat(records, lambda r: smoothed(r, source, smoother))[1]

    report["fusion"], fusion = {}, None
    for name, columns in COLUMNS.items():  # cheaper (detector-only) first
        classifier, n = fit_fusion(model, source, columns)
        _, candidate = flat(records, lambda r: (classifier.predict_proba(
            features(r, source)[:, columns])[:, 1] >= 0.5).astype(int))
        result = dict(**metrics(truth, candidate), **mcnemar(truth, current, candidate), fit_slots=n)
        report["fusion"][name] = result
        if fusion is None and result["p_value"] < ALPHA:
            fusion = dict(columns=name, threshold=0.5)
    lock = dict(version=3, selected_on=SELECT, source=source, smoother=list(smoother), fusion=fusion)
    report["locked"] = lock
    LOCK_FILE.write_text(json.dumps(lock))
    (DEST / "improve_dev.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def failure_breakdown(records, predict):
    """Error counts by weather, camera and slot size tercile (small slot = far from the camera)."""
    rows = []
    for r in records:
        pred = predict(r)
        weather = r["path"].parts[-4] if r["path"].is_relative_to(CNR) else r["path"].parts[-3]
        camera = r["path"].parent.name if r["path"].is_relative_to(CNR) else r["path"].parts[-4]
        import cv2
        areas = [cv2.contourArea(np.asarray(p, np.float32)) for _, p, _ in r["slots"]]
        for (sid, _, truth), p, area in zip(r["slots"], pred, areas):
            rows.append(dict(weather=weather.upper(), camera=camera, area=area, truth=int(truth), pred=int(p)))
    cuts = np.quantile([row["area"] for row in rows], [1 / 3, 2 / 3])
    out = defaultdict(lambda: defaultdict(lambda: dict(slots=0, fp=0, fn=0)))
    for row in rows:
        size = "far (small)" if row["area"] < cuts[0] else "middle" if row["area"] < cuts[1] else "near (large)"
        for key, value in (("weather", row["weather"]), ("camera", row["camera"]), ("slot_size", size)):
            cell = out[key][value]
            cell["slots"] += 1
            cell["fp"] += int(row["pred"] and not row["truth"])
            cell["fn"] += int(row["truth"] and not row["pred"])
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def final_predict(lock, classifier):
    source, smoother = lock["source"], tuple(lock["smoother"])
    fusion = lock["fusion"]

    def predict(record):
        if fusion is None:
            return smoothed(record, source, smoother)
        p = classifier.predict_proba(features(record, source)[:, COLUMNS[fusion["columns"]]])[:, 1]
        current = (p >= fusion["threshold"]).astype(int)
        past = record["past"][source][max(0, len(record["past"][source]) - (smoother[0] - 1)):]
        return smooth_sequence([*past, current], *smoother)
    return predict


def test():
    lock = json.loads(LOCK_FILE.read_text())
    model = YOLO(MODEL)
    source, smoother = lock["source"], tuple(lock["smoother"])
    classifier = fit_fusion(model, source, COLUMNS[lock["fusion"]["columns"]])[0] if lock["fusion"] else None
    # Also fit the fusion that was not chosen, to report it honestly on the test sets.
    probes = {name: fit_fusion(model, source, cols)[0] for name, cols in COLUMNS.items()}
    report = dict(locked=lock)
    for split in ("dev2", "team", "cnr", "cnr2"):
        records = collect(split, model, sorted({"full1600", source}), smoother[0] - 1)
        before = score(records, lambda r: states(r, "full1600"))
        crop = score(records, lambda r: states(r, source))
        temporal = score(records, lambda r: smoothed(r, source, smoother))
        fusion = {f"{name}-0.5": score(records, lambda r, c=c, n=name: (
            c.predict_proba(features(r, source)[:, COLUMNS[n]])[:, 1] >= 0.5).astype(int))
            for name, c in probes.items()}
        predict = final_predict(lock, classifier)
        final = score(records, predict)
        with (DEST / f"{split}_improve_slots.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "slot_id", "ground_truth", "locked_system", "final"])
            for r in records:
                for (sid, _, t), a, b in zip(r["slots"], states(r, "full1600"), predict(r)):
                    writer.writerow([r["path"].relative_to(DATA).as_posix(), sid, t, int(a), int(b)])
        truth, old = flat(records, lambda r: states(r, "full1600"))
        report[split] = dict(images=len(records), locked_system=before, **{source: crop},
                             temporal=temporal, fusion_probe=fusion, final=final,
                             final_vs_locked=mcnemar(truth, old, flat(records, predict)[1]),
                             frames_with_history=sum(bool(r["past"][source]) for r in records),
                             failures_before=failure_breakdown(records, lambda r: states(r, "full1600")),
                             failures_final=failure_breakdown(records, predict))
        print(split, json.dumps({k: v for k, v in report[split].items() if not k.startswith("failures")}, indent=1))
    (DEST / "improve_test.json").write_text(json.dumps(report, indent=2))


def speed():
    """CPU FPS of the detection step per frame, after warm-up, 3 runs (median)."""
    from parking import vehicle_boxes, vehicle_boxes_roi, clahe
    lock = json.loads(LOCK_FILE.read_text())
    model = YOLO(MODEL)
    frames = [read(p) for p in sample("team")[::5]] + [read(p) for p in sample("cnr")[::9]]
    size, crop, contrast = BOX_SOURCES[lock["source"]]

    def chosen(image, slots):
        frame = clahe(image) if contrast else image
        return vehicle_boxes_roi(model, frame, slots, size) if crop else vehicle_boxes(model, frame, size)
    methods = {"full1600": lambda image, slots: vehicle_boxes(model, image, 1600), lock["source"]: chosen}
    if lock["fusion"]:
        classifier = fit_fusion(model, lock["source"], COLUMNS[lock["fusion"]["columns"]])[0]
        cols = COLUMNS[lock["fusion"]["columns"]]

        def final(image, slots):
            x = detector_features(slots, chosen(image, slots), *LOCKED[1:])
            if lock["fusion"]["columns"] != "detector":  # appearance only when the model uses it
                x = np.c_[x, appearance_features(image, slots)][:, cols]
            return classifier.predict_proba(x)
        methods["final"] = final
    out = {}
    for name, run in methods.items():
        run(*frames[0])
        rates = []
        for _ in range(3):
            start = time.perf_counter()
            for image, slots in frames:
                boxes = run(image, slots)
                if name != "final":
                    match_slots(slots, boxes, *LOCKED[1:])
            rates.append(len(frames) / (time.perf_counter() - start))
        out[name] = dict(fps=rates, median_fps=statistics.median(rates), frames=len(frames))
    (DEST / "improve_speed.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def export(activate=False):
    """Copy results to docs/experiments/improvements/. With --activate the web app also uses them.

    v3 is not activated: it did not improve the unseen lot (CNRPark-EXT) and is 2.5x slower.
    """
    import joblib
    import shutil
    target = DATA.parent / "docs/experiments/improvements"
    target.mkdir(exist_ok=True)
    lock = json.loads(LOCK_FILE.read_text())
    for name in ["improve_dev.json", "improve_test.json", "improve_speed.json", "improve_locked.json",
                 *(f"v{v}_improve_{k}.json" for v in (1, 2) for k in ("dev", "test", "speed", "locked"))]:
        if (DEST / name).exists():
            shutil.copyfile(DEST / name, target / name)
    if activate:
        app_dir = DATA.parent / "docs/experiments"
        shutil.copyfile(LOCK_FILE, app_dir / "improve_locked.json")
        if lock["fusion"]:
            classifier = fit_fusion(YOLO(MODEL), lock["source"], COLUMNS[lock["fusion"]["columns"]])[0]
            joblib.dump(classifier, app_dir / "fusion.joblib", compress=3)
    print("exported to", target, "(active in app)" if activate else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "test", "speed", "export"])
    parser.add_argument("--activate", action="store_true", help="export: make the web app use these settings")
    args = parser.parse_args()
    if args.stage == "export":
        export(args.activate)
    else:
        {"dev": develop, "test": test, "speed": speed}[args.stage]()
