"""v4: choose only what helps on BOTH PKLot lots, then test once on a fresh CNRPark-EXT set.

Why v4: v3 was chosen on one lot (PUCPR) and picked input 2240. That helps PUCPR, where a
slot is ~49 px wide at 1600, but over-enlarges CNRPark-EXT, where a slot is already ~104 px
wide at 1600. v3 did not transfer to the unseen lot.

Candidates (stage by stage, each must pass the rule to be kept):
  1. scale : adaptive input size per camera, so the narrow slots become T px wide
             (T = 40 ... 90), from the slot polygons only (no labels, no image content)
  2. TTA   : Ultralytics test-time augmentation (flip + smaller scales) at the chosen size
  3. ML    : the fusion classifier (detector / all features), trained on UFPR04 only

Rule: pooled over dev2 (UFPR05) + team (PUCPR), one-sided exact McNemar p < 0.05 against
the current system, AND no more wrong slots than the current system on either lot alone.
CNRPark-EXT is never used to choose. The test set `cnr3` (ranks 12..23 per camera and
weather, 324 images) was created before this selection and is opened once by `test`.

    python src/improve_v4.py dev
    python src/improve_v4.py test
    python src/improve_v4.py speed
"""
import argparse
import json
import statistics
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from ultralytics import YOLO

from baseline_demo import DATA, MODEL
from cache import cached_boxes
from evaluate import DEST, metrics, read
from improve import ALPHA, COLUMNS, LOCKED, fresh_cnr, mcnemar, split_paths
from parking import adaptive_size, appearance_features, detector_features, match_slots, vehicle_boxes

LOCK_FILE = DEST / "v4_locked.json"
SELECT = ("dev2", "team")
TARGETS = (40, 50, 60, 70, 80, 90)


def paths(split):
    return fresh_cnr(12, 12) if split == "cnr3" else split_paths(split)


def size_of(source, image, slots):
    """'full1600' -> 1600; 'adapt60' -> per-camera size; prefix 'tta_' only adds augmentation."""
    name = source.removeprefix("tta_")
    if name.startswith("adapt"):
        return adaptive_size(image.shape, slots, int(name[5:]))
    return int(name[4:])


def boxes_for(model, path, image, slots, source):
    return cached_boxes(model, path, image, size_of(source, image, slots),
                        augment=source.startswith("tta_"))


def collect(split, model, sources):
    records = []
    for path in paths(split):
        image, slots = read(path)
        records.append(dict(split=split, path=path, image=image, slots=slots,
                            truth=np.array([s[2] for s in slots]),
                            boxes={s: boxes_for(model, path, image, slots, s) for s in sources}))
    return records


def plain(source):
    return lambda r: match_slots(r["slots"], r["boxes"][source], *LOCKED[1:])


def feature_matrix(record, source, columns):
    x = detector_features(record["slots"], record["boxes"][source], *LOCKED[1:])
    if columns != "detector":
        x = np.c_[x, appearance_features(record["image"], record["slots"])]
    return x


def fit_fusion(model, source, columns):
    records = collect("fit", model, [source])
    x = np.concatenate([feature_matrix(r, source, columns) for r in records])
    y = np.concatenate([r["truth"] for r in records])
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=0).fit(x, y)


def fused(classifier, source, columns, threshold=0.5):
    return lambda r: (classifier.predict_proba(feature_matrix(r, source, columns))[:, 1] >= threshold).astype(int)


def evaluate_candidate(records, current, candidate):
    """Pooled McNemar + per-lot error counts for the selection rule."""
    truth = np.concatenate([r["truth"] for r in records])
    old = np.concatenate([current(r) for r in records])
    new = np.concatenate([candidate(r) for r in records])
    result = dict(**metrics(truth, new), **mcnemar(truth, old, new), per_lot={})
    for split in SELECT:
        part = [r for r in records if r["split"] == split]
        t = np.concatenate([r["truth"] for r in part])
        before = int(np.sum(np.concatenate([current(r) for r in part]) != t))
        after = int(np.sum(np.concatenate([candidate(r) for r in part]) != t))
        result["per_lot"][split] = dict(errors_before=before, errors_after=after)
    result["passes"] = bool(result["p_value"] < ALPHA and all(
        v["errors_after"] <= v["errors_before"] for v in result["per_lot"].values()))
    return result


def best_passing(results):
    passing = {k: v for k, v in results.items() if v["passes"]}
    return min(passing, key=lambda k: passing[k]["fp"] + passing[k]["fn"]) if passing else None


def develop():
    model = YOLO(MODEL)
    scale_sources = ["full1600"] + [f"adapt{t}" for t in TARGETS]
    records = [r for s in SELECT for r in collect(s, model, scale_sources)]
    report = dict(rule=f"pooled {'+'.join(SELECT)} McNemar p < {ALPHA} and no lot gets worse",
                  images={s: sum(r["split"] == s for r in records) for s in SELECT},
                  sizes={s: sorted({size_of(f"adapt{t}", r["image"], r["slots"]) for r in records if r["split"] == s})
                         for s in SELECT for t in [60]})
    current_source, current = "full1600", plain("full1600")

    report["scale"] = {s: evaluate_candidate(records, current, plain(s)) for s in scale_sources[1:]}
    chosen = best_passing(report["scale"])
    if chosen:
        current_source, current = chosen, plain(chosen)

    tta = "tta_" + current_source
    for r in records:
        r["boxes"][tta] = boxes_for(model, r["path"], r["image"], r["slots"], tta)
    report["tta"] = {tta: evaluate_candidate(records, current, plain(tta))}
    if report["tta"][tta]["passes"]:
        current_source, current = tta, plain(tta)

    report["fusion"], fusion = {}, None
    for columns in COLUMNS:
        classifier = fit_fusion(model, current_source, columns)
        report["fusion"][columns] = evaluate_candidate(records, current, fused(classifier, current_source, columns))
    chosen = best_passing(report["fusion"])
    if chosen:
        fusion = dict(columns=chosen, threshold=0.5)
    lock = dict(version=4, selected_on=list(SELECT), source=current_source, fusion=fusion)
    report["locked"] = lock
    LOCK_FILE.write_text(json.dumps(lock))
    (DEST / "v4_dev.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


def final_predictor(model, lock):
    if not lock["fusion"]:
        return plain(lock["source"])
    columns = lock["fusion"]["columns"]
    return fused(fit_fusion(model, lock["source"], columns), lock["source"], columns, lock["fusion"]["threshold"])


def test():
    lock = json.loads(LOCK_FILE.read_text())
    model = YOLO(MODEL)
    predict = final_predictor(model, lock)
    report = dict(locked=lock)
    for split in ("dev2", "team", "cnr", "cnr2", "cnr3"):
        records = collect(split, model, sorted({"full1600", lock["source"]}))
        truth = np.concatenate([r["truth"] for r in records])
        old = np.concatenate([plain("full1600")(r) for r in records])
        new = np.concatenate([predict(r) for r in records])
        report[split] = dict(images=len(records), locked_system=metrics(truth, old), v4=metrics(truth, new),
                             v4_vs_locked=mcnemar(truth, old, new),
                             sizes=dict(zip(*np.unique([size_of(lock["source"], r["image"], r["slots"])
                                                        for r in records], return_counts=True))))
        report[split]["sizes"] = {int(k): int(v) for k, v in report[split]["sizes"].items()}
        print(split, {k: (round(v["accuracy"] * 100, 2), v["fp"] + v["fn"]) for k, v in report[split].items()
                      if k in ("locked_system", "v4")}, report[split]["v4_vs_locked"])
    (DEST / "v4_test.json").write_text(json.dumps(report, indent=2))


def speed():
    lock = json.loads(LOCK_FILE.read_text())
    model = YOLO(MODEL)
    frames = [read(p) for p in split_paths("team")[::5]] + [read(p) for p in split_paths("cnr")[::9]]
    classifier = None
    if lock["fusion"]:
        classifier = fit_fusion(model, lock["source"], lock["fusion"]["columns"])

    def v4(image, slots):
        boxes = vehicle_boxes(model, image, size_of(lock["source"], image, slots),
                              augment=lock["source"].startswith("tta_"))
        if classifier is None:
            return match_slots(slots, boxes, *LOCKED[1:])
        r = dict(slots=slots, image=image, boxes={"s": boxes})
        return classifier.predict_proba(feature_matrix(r, "s", lock["fusion"]["columns"]))[:, 1] >= 0.5

    methods = {"locked": lambda image, slots: match_slots(slots, vehicle_boxes(model, image, 1600), *LOCKED[1:]),
               "v4": v4}
    out = {}
    for name, run in methods.items():
        run(*frames[0])
        rates = []
        for _ in range(3):
            start = time.perf_counter()
            for image, slots in frames:
                run(image, slots)
            rates.append(len(frames) / (time.perf_counter() - start))
        out[name] = dict(fps=rates, median_fps=statistics.median(rates), frames=len(frames))
    (DEST / "v4_speed.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["dev", "test", "speed"])
    {"dev": develop, "test": test, "speed": speed}[parser.parse_args().stage]()
