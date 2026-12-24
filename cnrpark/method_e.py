"""Team 6 - method E: method D, plus a second network for slots that are dark.

In the dark a car is only a few grey levels different from the road, so SlotNet sees an almost flat patch.
NightNet is the same network with two changes, used only for dark slots (mean brightness 1.5 to 40 of 255):
  1. it first removes sensor noise (small blur) and then stretches the contrast more;
  2. it was trained with more dark slots: real ones, NDISPark (another car park) and artificial night.
Below 1.5 the camera recorded nothing, so nothing can be done there.

  python method_e.py DATA_FOLDER test_list.txt pred_test_e.csv        # YOLO + A + B + C + D + E
"""
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from make_gt import key_from_path
from method_a import MODEL, detect, read_image, read_list, slots_of
from method_c import SIZE, WEAK, busy_system
from method_d import VOTE, SlotNet, cut_patch, load_nets, net_score

NIGHT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slotnet_night.pt")
NIGHT_RECIPE = "yolo11n layers 0-6, 96 px, night: blur 1.0, std + 0.01"
DARK, BLACK = 40, 1.5                                # mean brightness of the middle of the patch


def blur(x, sigma=1.0):
    line = torch.exp(-torch.arange(-3, 4, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    line = (line / line.sum()).view(1, 1, 1, 7).expand(3, 1, 1, 7)
    x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), line, groups=3)
    return F.conv2d(x, line.transpose(2, 3), groups=3)


class NightNet(SlotNet):
    def forward(self, x):
        mean = x.mean((1, 2, 3), keepdim=True)
        dark = ((0.20 - mean) / 0.10).clamp(0, 1)             # 0 = normal light, 1 = night
        x = x + dark * (blur(x) - x)                          # night: remove sensor noise first,
        std = x.std((1, 2, 3), keepdim=True) + 0.03 - 0.02 * dark                        # then stretch the contrast more
        f = self.body((x - mean) / std * 0.2 + 0.45)
        return self.fc(self.drop(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))).squeeze(1)


def load_night(file=NIGHT_WEIGHTS):
    if not os.path.exists(file):
        sys.exit(f"{file} is missing. It comes with the project, or make it again with train_night.py")
    saved = torch.load(file, map_location="cpu", weights_only=True)
    if saved["recipe"] != NIGHT_RECIPE:
        sys.exit(f"{file} was trained as '{saved['recipe']}' but this code is '{NIGHT_RECIPE}'")
    nets = []
    for weights in saved["nets"]:
        net = NightNet()
        net.load_state_dict(weights)
        nets.append(net.eval())
    return nets


def load_all():
    return load_nets(), load_night()


def brightness(patches):
    return patches[:, 16:80, 16:80].mean((1, 2, 3))


def busy_night(image, slots, boxes, nets):
    """The full system A+B+C+D+E. Used by scoring and by the app. nets = load_all()."""
    day, night = nets
    patches = np.stack([cut_patch(image, *s[1:]) for s in slots])
    light = brightness(patches)
    dark = (light >= BLACK) & (light < DARK)
    score = np.where(busy_system(image, slots, boxes), VOTE, -VOTE)
    if (~dark).any():
        score[~dark] += net_score(day, patches[~dark])
    if dark.any():
        score[dark] += net_score(night, patches[dark])
    return score > 0


def main(root, list_file, out_file):
    paths = read_list(list_file)
    slots, nets, model = slots_of(root, paths), load_all(), YOLO(MODEL)
    detect(model, np.zeros((750, 1000, 3), np.uint8), SIZE, WEAK)                        # warm-up
    rows, seconds = [], []
    for p in paths:
        image, cam_slots = read_image(root, p), slots[p.split("/")[-2]]
        start = time.perf_counter()
        busy = busy_night(image, cam_slots, detect(model, image, SIZE, WEAK), nets)
        seconds.append(time.perf_counter() - start)
        rows.append([key_from_path(p), int((~busy).sum())])
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)
    ms = 1000 * np.median(seconds)
    print(f"{len(rows)} pictures -> {out_file}   median {ms:.0f} ms per picture ({1000 / ms:.1f} FPS)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
