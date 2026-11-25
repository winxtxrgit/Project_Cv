"""Export suggested boxes for review on 300 UFPR04 training images."""
import csv
import json

import cv2
from ultralytics import YOLO

from baseline_demo import DATA, MODEL
from evaluate import DEST
from parking import vehicle_boxes


def main():
    model = YOLO(MODEL)
    with (DEST / "annotation_queue.csv").open() as f:
        rows = list(csv.DictReader(f))
    # This file is machine-generated. Human annotations belong in a separate export.
    output = DEST / "box_suggestions.jsonl"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w") as f:
        for row in rows:
            image = cv2.imread(str(DATA / row["image_id"]))
            if image is None:
                raise ValueError(f"Unreadable image: {row['image_id']}")
            boxes = vehicle_boxes(model, image, 1600)
            proposals = [
                dict(xyxy=[round(float(v), 1) for v in box[:4]],
                     confidence=round(float(box[4]), 4), category=model.names[int(box[5])])
                for box in boxes
            ]
            f.write(json.dumps(dict(image_id=row["image_id"], width=image.shape[1],
                                    height=image.shape[0], suggestions=proposals)) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    main()
