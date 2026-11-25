"""Measure the exact default tracker on independent stills and isolate matching on dev."""
import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from ultralytics import solutions, YOLO

from baseline_demo import DATA, MODEL, centre_predictions
from evaluate import DEST, metrics, read, sample
from parking import vehicle_boxes


def main():
    config = json.loads((DEST / "locked.json").read_text())
    model = YOLO(MODEL)
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        regions = Path(tmp) / "regions.json"
        for split in ("dev", "team", "cnr"):
            truth, track, centres = [], [], []
            with (DEST / f"{split}_track.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["image_id", "slot_id", "ground_truth", "prediction"])
                for path in sample(split):
                    image, slots = read(path)
                    regions.write_text(json.dumps([{"points": p} for _, p, _ in slots]))
                    with patch("ultralytics.solutions.solutions.check_imshow", return_value=False):
                        pm = solutions.ParkingManagement(model=MODEL, json_file=str(regions), device="cpu",
                                                        tracker="tracktrack.yaml", show=False, verbose=False)
                    result = pm.process(image.copy())
                    pred = centre_predictions(slots, [pm.get_enclosing_box(b) for b in pm.boxes])
                    if sum(pred) != result.filled_slots:
                        raise RuntimeError(f"Tracker count mismatch on {path}")
                    truth.extend(s[2] for s in slots)
                    track.extend(pred)
                    for (sid, _, occupied), value in zip(slots, pred):
                        writer.writerow([path.relative_to(DATA), sid, occupied, value])
                    if split == "dev" and isinstance(config, list):
                        size, conf, _ = config
                        boxes = vehicle_boxes(model, image, size)
                        centres.extend(centre_predictions(slots, boxes[boxes[:, 4] >= conf]))
            scores[split] = {"track": metrics(truth, track)}
            if centres:
                scores[split]["same_boxes_centre"] = metrics(truth, centres)
    (DEST / "audit.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
