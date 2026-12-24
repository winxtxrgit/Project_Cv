"""Predict slots from a CSV manifest with image,regions columns."""
import argparse
import csv
import tempfile
from pathlib import Path

import cv2

from app import read_regions
from system import system


def run(manifest, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            writer = csv.writer(f)
            writer.writerow(["image_id", "slot_id", "prediction"])
            with manifest.open(newline="") as source:
                reader = csv.DictReader(source)
                if not {"image", "regions"}.issubset(reader.fieldnames or []):
                    raise ValueError("Manifest requires image and regions columns")
                for row in reader:
                    path = manifest.parent / row["image"]
                    frame = cv2.imread(str(path))
                    if frame is None:
                        raise ValueError(f"Unreadable image: {path}")
                    slots = read_regions(manifest.parent / row["regions"])
                    states = system().frame_states(frame, slots)  # stills: no temporal smoothing
                    for (sid, _, _), state in zip(slots, states):
                        writer.writerow([row["image"], sid, int(state)])
            f.flush()
            temporary.replace(output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.manifest.resolve() == args.output.resolve():
        parser.error("Manifest and output must be separate files")
    run(args.manifest, args.output)
