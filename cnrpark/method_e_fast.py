"""Team 6 - method E, made faster. Same networks and rule, unnecessary work is left out. Steps 1 and 3 cannot change
an answer. Step 2 can: compared with method_e.py, 0 of 9882 tuning slots and 1 of 6340 test slots are different.

  1. YOLO's vote (A+B+C) is worth 1 point. If the networks give every slot more than 1 point (or -1 and less),
     the vote cannot change any answer, so YOLO is not run at all for this picture.
  2. Three networks look at a slot twice each. The first look decides alone if it is very sure (more than 3 points).
     The other five looks are only for unsure slots. 3 was chosen on hidden tuning cameras: from 2.5 up, not one
     of 9882 slots changed. Dark slots always get all looks.
  3. Convolution and batch norm are joined into one step (same result, less work).

  python method_e_fast.py DATA_FOLDER test_list.txt pred_test_e_fast.csv
"""
import csv
import sys
import time

import numpy as np
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv

from make_gt import key_from_path
from method_a import MODEL, detect, read_image, read_list, slots_of
from method_c import SIZE, WEAK, busy_system
from method_d import VIEWS, VOTE, cut_patch, view
from method_e import BLACK, DARK, brightness, load_all

SURE = 3.0


def join_layers(net):
    for m in net.modules():
        if isinstance(m, Conv) and hasattr(m, "bn"):
            m.conv = fuse_conv_bn_eval(m.conv, m.bn)
            del m.bn
            m.forward = m.forward_fuse
    return net.to(memory_format=torch.channels_last)


def load_fast():
    return [[join_layers(net) for net in nets] for nets in load_all()]


def looks(nets, x, which):
    """Sum of the scores of the chosen (net, view) pairs."""
    total = 0
    for v in sorted({v for _, v in which}):
        span, mirrored = VIEWS[v]
        seen = view(x.flip(3) if mirrored else x, span).contiguous(memory_format=torch.channels_last)
        total = total + sum(nets[n](seen) for n, w in which if w == v)
    return total


def scores(nets, patches, sure):
    x = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255
    every = [(n, v) for n in range(len(nets)) for v in range(len(VIEWS))]
    with torch.inference_mode():
        first = looks(nets, x, every[:1])
        ask = first.abs() <= sure
        if ask.any():
            first[ask] = (first[ask] + looks(nets, x[ask], every[1:])) / len(every)
    return first.numpy()


def busy_fast(image, slots, find_boxes, nets):
    """The full system A+B+C+D+E. find_boxes() runs YOLO and is only called when its vote can matter."""
    day, night = nets
    patches = np.stack([cut_patch(image, *s[1:]) for s in slots])
    light = brightness(patches)
    dark = (light >= BLACK) & (light < DARK)
    score = np.zeros(len(slots))
    if (~dark).any():
        score[~dark] = scores(day, patches[~dark], SURE)
    if dark.any():
        score[dark] = scores(night, patches[dark], np.inf)
    if np.any((score > -VOTE) & (score <= VOTE)):
        score += np.where(busy_system(image, slots, find_boxes()), VOTE, -VOTE)
    return score > 0


def main(root, list_file, out_file):
    paths = read_list(list_file)
    slots, nets, model = slots_of(root, paths), load_fast(), YOLO(MODEL)
    detect(model, np.zeros((750, 1000, 3), np.uint8), SIZE, WEAK)                        # warm-up
    rows, seconds, yolo = [], [], 0
    for p in paths:
        image, cam_slots = read_image(root, p), slots[p.split("/")[-2]]

        def find_boxes():
            nonlocal yolo
            yolo += 1
            return detect(model, image, SIZE, WEAK)
        start = time.perf_counter()
        busy = busy_fast(image, cam_slots, find_boxes, nets)
        seconds.append(time.perf_counter() - start)
        rows.append([key_from_path(p), int((~busy).sum())])
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)
    ms = 1000 * np.mean(seconds)
    print(f"{len(rows)} pictures -> {out_file}   mean {ms:.0f} ms per picture ({1000 / ms:.1f} FPS), "
          f"YOLO needed for {yolo} pictures")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
