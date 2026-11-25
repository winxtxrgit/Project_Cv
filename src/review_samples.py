"""Build the PKLot annotation queue and local gallery from development data."""
import csv
import hashlib
import json

import cv2
import numpy as np

from baseline_demo import DATA
from evaluate import DEST, PK, read, sample


def main():
    queue = DEST / "annotation_queue.csv"
    excluded = set(sample("train"))
    with queue.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "weather", "annotation_status"])
        for weather in ("Sunny", "Cloudy", "Rainy"):
            paths = [p for p in (PK / "UFPR04" / weather).rglob("*.jpg") if p not in excluded]
            paths.sort(key=lambda p: hashlib.sha256(p.relative_to(DATA).as_posix().encode()).digest())
            for path in paths[:100]:
                writer.writerow([path.relative_to(DATA).as_posix(), weather, "pending"])
    with (DEST / "dev_slots.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (DEST / "dev_track.csv").open() as f:
        tracks = {(r["image_id"], r["slot_id"]): r["prediction"] for r in csv.DictReader(f)}
    # Show distinct, observable failures with the corresponding full source image.
    config = json.loads((DEST / "locked.json").read_text())
    key = "-".join(map(str, config)) if isinstance(config, list) else config
    examples = {
        "track_misses_detect_finds": lambda r: r["ground_truth"] == r["detect640"] == "1" and tracks[(r["image_id"],r["slot_id"])] == "0",
        "detect_misses_final_finds": lambda r: r["ground_truth"] == r[key] == "1" and r["detect640"] == "0",
        "final_false_occupied": lambda r: r["ground_truth"] == "0" and r[key] == "1",
    }
    gallery = DEST / "gallery"
    gallery.mkdir(exist_ok=True)
    with (gallery / "examples.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "image_id", "slot_id", "ground_truth", "track", "detect", "final"])
        used = set()
        for name, matches in examples.items():
            row = next((r for r in rows if r["image_id"] not in used and matches(r)), None)
            if row is None:
                continue
            path, sid = row["image_id"], row["slot_id"]
            used.add(path)
            image, slots = read(DATA / path)
            points = next(p for i,p,_ in slots if i == sid)
            cv2.polylines(image, [np.array(points, np.int32)], True, (0,180,255), 4)
            cv2.putText(image, f"slot {sid} | {name}", (12,32), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,170,255), 2)
            if not cv2.imwrite(str(gallery / f"{name}.jpg"), image):
                raise OSError(f"Could not write {name}")
            writer.writerow([name, path, sid, row["ground_truth"], tracks[path,sid], row["detect640"], row[key]])


if __name__ == "__main__":
    main()
