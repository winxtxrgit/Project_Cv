"""Team 6 - method D (trained model): SlotNet, a small CNN that looks at ONE slot and says free or busy.

YOLO asks "where are the cars?" in the whole picture. SlotNet asks "is there a car in THIS slot?", so a car
behind branches or in glare still gives a signal. It is trained by train_slotnet.py with labels of cameras
2, 3, 4, 5, 8, 9 only. No label is read here.

Final rule: SlotNet gives a score, above 0 means "looks busy". Methods A+B+C vote with 1 point:
  A+B+C say busy -> score + 1        A+B+C say free -> score - 1        busy if the total is above 0

  python method_d.py predict DATA_FOLDER test_list.txt pred_test_d.csv    # the full system (A+B+C+D)
  python method_d.py alone   DATA_FOLDER test_list.txt pred_test_net.csv  # SlotNet without YOLO, much faster
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

from make_gt import key_from_path
from method_a import MODEL, detect, read_image, read_list, slots_of
from method_c import SIZE, WEAK, busy_system

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slotnet.pt")
RECIPE = "yolo11n layers 0-6, 96 px, std + 0.03"   # change this text when SlotNet or its input changes
VOTE = 1.0                               # points for A+B+C, chosen on hidden tuning cameras (1 to 1.5 is equal)
VIEWS = [(1.0, False), (1.2, True)]      # each net looks twice: zoom, mirrored or not
PATCH, SPAN = 96, 1.5                    # a patch is 96x96 pixels and shows 1.5 slot widths


class SlotNet(nn.Module):
    """First 7 layers of YOLO11n (they already know what cars look like) + one new output. About 310,000 weights."""
    def __init__(self):
        super().__init__()
        layers = YOLO(MODEL).model.model
        self.body = nn.Sequential(*[layers[i].float() for i in range(7)])
        self.drop, self.fc = nn.Dropout(0.3), nn.Linear(2 * 128, 1)

    def forward(self, x):
        mean, std = x.mean((1, 2, 3), keepdim=True), x.std((1, 2, 3), keepdim=True) + 0.03
        f = self.body((x - mean) / std * 0.2 + 0.45)          # sun or rain: every patch gets the same brightness
        return self.fc(self.drop(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))).squeeze(1)


def cut_patch(image, x, y, w, h):
    """The slot and a little of its surroundings, resized to 96x96."""
    fx, fy = PATCH / (SPAN * w), PATCH / (SPAN * h)
    left, top = (max(0, int(x - w)), max(0, int(y - h))) if fx < 0.75 else (0, 0)
    if fx < 0.75:                                             # big slot: blur a little before shrinking
        image = cv2.GaussianBlur(image[top:int(y + 2 * h), left:int(x + 2 * w)], (0, 0), 0.4 / fx)
    move = np.float32([[fx, 0, PATCH / 2 - fx * (x + w / 2 - left)], [0, fy, PATCH / 2 - fy * (y + h / 2 - top)]])
    return cv2.warpAffine(image, move, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def view(x, span, size=PATCH):
    """The middle of the patches, showing `span` slot widths."""
    move = torch.zeros(len(x), 2, 3, device=x.device)
    move[:, 0, 0] = move[:, 1, 1] = span / SPAN
    return F.grid_sample(x, F.affine_grid(move, (len(x), 3, size, size), align_corners=False),
                         align_corners=False, padding_mode="border")


def net_score(nets, patches):
    """Mean score over all nets and views."""
    x = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255
    views = torch.cat([view(x.flip(3) if mirrored else x, span) for span, mirrored in VIEWS])
    with torch.inference_mode():
        return sum(net(views) for net in nets).view(len(VIEWS), -1).mean(0).numpy() / len(nets)


def load_nets(file=WEIGHTS):
    if not os.path.exists(file):
        sys.exit(f"{file} is missing. It comes with the project, or make it again with train_slotnet.py")
    saved = torch.load(file, map_location="cpu", weights_only=True)
    if saved["recipe"] != RECIPE:                             # weights of another version would load but count wrong
        sys.exit(f"{file} was trained as '{saved['recipe']}' but this code is '{RECIPE}'")
    nets = []
    for weights in saved["nets"]:
        net = SlotNet()
        net.load_state_dict(weights)
        nets.append(net.eval())
    return nets


def slot_scores(image, slots, nets):
    return net_score(nets, np.stack([cut_patch(image, *s[1:]) for s in slots]))


def slot_light(image, slots):
    """Mean brightness (0-255) of the slots. On real night pictures of hidden cameras, below 12: about 11 % of the
    slots wrong; from 12 to 70: about 1.4 %."""
    return float(np.mean([cut_patch(image, *s[1:])[16:80, 16:80].mean() for s in slots]))


def busy_final(image, slots, boxes, nets):
    """The full system A+B+C+D. boxes: YOLO boxes with confidence >= WEAK. Used by scoring and by the app."""
    vote = np.where(busy_system(image, slots, boxes), VOTE, -VOTE)
    return slot_scores(image, slots, nets) + vote > 0


def main(stage, root, list_file, out_file):
    paths = read_list(list_file)
    slots, nets = slots_of(root, paths), load_nets()
    if stage == "predict":
        model = YOLO(MODEL)
        detect(model, np.zeros((750, 1000, 3), np.uint8), SIZE, WEAK)                    # warm-up
    rows, seconds = [], []
    for p in paths:
        image, cam_slots = read_image(root, p), slots[p.split("/")[-2]]
        start = time.perf_counter()
        if stage == "predict":
            busy = busy_final(image, cam_slots, detect(model, image, SIZE, WEAK), nets)
        else:
            busy = slot_scores(image, cam_slots, nets) > 0
        seconds.append(time.perf_counter() - start)
        rows.append([key_from_path(p), int((~busy).sum())])
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)
    ms = 1000 * np.median(seconds)
    print(f"{len(rows)} pictures -> {out_file}   median {ms:.0f} ms per picture ({1000 / ms:.1f} FPS)")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in ("predict", "alone"):
        sys.exit(__doc__)
    main(*sys.argv[1:5])
