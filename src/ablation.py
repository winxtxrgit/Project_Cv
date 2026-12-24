"""Which part of the system does the work? Same YOLO boxes, change one piece at a time.

  A  detect 640, conf 0.25, centre rule          (vehicle classes only, so close to but not exactly ParkingManagement)
  B  detect 1600, conf 0.25, centre rule          (bigger input only)
  C  detect 1600, conf 0.04, centre rule          (+ low confidence)
  D  detect 1600, conf 0.04, one-to-one overlap   (= the locked system)

    python src/ablation.py      # outputs/evaluation/ablation.json (uses the box cache)
"""
import json

from ultralytics import YOLO

from baseline_demo import MODEL, centre_predictions
from cache import cached_boxes
from evaluate import DEST, metrics, read
from improve import mcnemar, split_paths
from parking import match_slots


def main():
    model = YOLO(MODEL)
    report = {}
    for split in ("dev2", "team", "cnr", "cnr2"):
        truth, preds = [], {k: [] for k in "ABCD"}
        for path in split_paths(split):
            image, slots = read(path)
            truth.extend(s[2] for s in slots)
            small = cached_boxes(model, path, image, 640)
            big = cached_boxes(model, path, image, 1600)
            preds["A"].extend(centre_predictions(slots, small[small[:, 4] >= 0.25]))
            preds["B"].extend(centre_predictions(slots, big[big[:, 4] >= 0.25]))
            preds["C"].extend(centre_predictions(slots, big[big[:, 4] >= 0.04]))
            preds["D"].extend(match_slots(slots, big, 0.04, 0.18))
        report[split] = {k: metrics(truth, v) for k, v in preds.items()}
        report[split]["D_vs_C"] = mcnemar(truth, preds["C"], preds["D"])
        print(split, {k: round(v["accuracy"] * 100, 2) for k, v in report[split].items() if k in "ABCD"},
              report[split]["D_vs_C"])
    (DEST / "ablation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
