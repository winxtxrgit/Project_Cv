"""Team 6 - trains NightNet (method E). Same training as train_slotnet.py, with more dark slots.
Uses pictures and labels of cameras 2, 3, 4, 5, 8, 9 ONLY, plus NDISPark (another car park, no camera of ours):
Ciampi et al., NDISPark, Zenodo 2022, doi 10.5281/zenodo.6560823, licence ODC-BY.

  python train_slotnet.py cut   DATA_FOLDER WORK_FOLDER       # first: cut our own slots
  python train_night.py   ndis  NDIS_FOLDER WORK_FOLDER       # cut the NDISPark slots
  python train_night.py   train WORK_FOLDER HELD SEED STEPS   # HELD = camera to hide (0 = hide none), STEPS = 600
  python train_night.py   join  WORK_FOLDER 0 1 2             # -> slotnet_night.pt
"""
import collections
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import train_slotnet as base
from method_d import cut_patch
from method_e import NIGHT_RECIPE, NIGHT_WEIGHTS, NightNet, brightness

VEHICLES = {2, 3, 4, 6, 8}                          # COCO numbers: bicycle, car, motorcycle, bus, truck


def square(box):
    side = np.sqrt(box[2] * box[3]) * 1.05
    return box[0] + box[2] / 2 - side / 2, box[1] + box[3] / 2 - side / 2, side


def ndis(folder, work):
    """Busy slot = a labelled car. Free slot = a place where a car stands in another picture of the same camera,
    but no vehicle touches it (more than 12 %) in this one. The cameras do not move, so no slots are drawn by hand."""
    dice, pictures, patches, info = np.random.default_rng(0), [], [], []
    for part, labels in (("train", "train_coco_annotations.json"), ("validation", "val_coco_annotations.json")):
        data, found = json.load(open(os.path.join(folder, part, labels))), collections.defaultdict(list)
        for a in data["annotations"]:
            if a["category_id"] in VEHICLES:
                found[a["image_id"]].append(a["bbox"] + [a["iscrowd"], a["category_id"]])
        for i in data["images"]:
            boxes = np.array(found[i["id"]], float).reshape(-1, 6)
            boxes[:, :4] *= 1000 / i["width"]
            camera = f"{i['file_name'].split('_')[0]}_{i['height']}"
            pictures.append((os.path.join(folder, part, "imgs", i["file_name"]), camera, boxes))
    for n, (file, camera, boxes) in enumerate(pictures):
        image = cv2.imread(file)
        high = round(image.shape[0] * 1000 / image.shape[1])
        image = cv2.resize(image, (1000, high), interpolation=cv2.INTER_AREA)

        def inside(x, y, d):
            return d >= 24 and min(x, y) > -0.15 * d and x + d < 1000 + 0.15 * d and y + d < high + 0.15 * d

        def add(x, y, d, busy):
            patches.append(cut_patch(image, x, y, d, d))
            info.append((101, 200000 + n, len(patches), busy))
        for b in boxes:
            if b[4] == 0 and b[5] in (3, 8) and 0.45 < b[2] / b[3] < 2.6 and inside(*square(b)):
                add(*square(b), 1)
        seen = []
        for m in dice.permutation([k for k, q in enumerate(pictures) if q[1] == camera]):
            for b in pictures[m][2] if m != n else ():
                x, y, d = square(b)
                if b[4] or b[5] != 3 or not inside(x, y, d):
                    continue
                if any(abs(x - s) < 0.5 * d and abs(y - t) < 0.5 * d for s, t in seen):
                    continue
                w = np.minimum(x + d, boxes[:, 0] + boxes[:, 2]) - np.maximum(x, boxes[:, 0])
                h = np.minimum(y + d, boxes[:, 1] + boxes[:, 3]) - np.maximum(y, boxes[:, 1])
                if len(boxes) and (w.clip(0) * h.clip(0)).max() / d ** 2 > 0.12:
                    continue
                seen.append((x, y))
                add(x, y, d, 0)
    np.save(os.path.join(work, "extra.npy"), np.stack(patches))
    np.save(os.path.join(work, "extra_info.npy"), np.array(info))
    print(len(patches), "slots, busy", sum(i[3] for i in info))


def night(x):
    """Turn a day patch into a night patch: very little light, coloured lamps, bright spots, sensor noise, 8-bit steps."""
    n, dev, side = len(x), x.device, x.shape[-1]

    def rnd(a, b, *shape):
        return torch.rand(n, *shape, device=dev) * (b - a) + a
    line = torch.linspace(-1, 1, side, device=dev)
    yy, xx = torch.meshgrid(line, line, indexing="ij")

    def spot(reach, low, high):
        far = (xx - rnd(-reach, reach, 1, 1)) ** 2 + (yy - rnd(-reach, reach, 1, 1)) ** 2
        return torch.exp(-far / (2 * rnd(low, high, 1, 1) ** 2))[:, None]
    light = 10 ** rnd(-1.6, -0.4, 1, 1, 1)                                                    # 2.5 % to 40 % of day light
    lamp = 1 + rnd(0, 6, 1, 1, 1) * spot(1.6, 0.3, 1.2)
    tint = torch.stack([rnd(0.3, 1.3), rnd(0.6, 1.1), rnd(0.4, 1.4)], 1)[:, :, None, None]
    x = x ** rnd(1, 1.8, 1, 1, 1) * light * lamp * tint
    for _ in range(2):                                                                        # head lamps, reflections
        colour = rnd(0.2, 1, 3, 1, 1)
        x = x + spot(1.3, 0.02, 0.12) * colour * rnd(0, 0.8, 1, 1, 1) * (rnd(0, 1, 1, 1, 1) < 0.25)
    grain = int(np.random.randint(24, side + 1))
    noise = F.interpolate(torch.randn(n, 3, grain, grain, device=dev), size=side, mode="bilinear")
    x = x + noise * rnd(0.001, 0.02, 1, 1, 1) * (0.3 + x.clamp(0, 1).sqrt())
    return (x.clamp(0, 1) * 255).round() / 255


def finish(x, rnd, sometimes):
    """Last step of the training changes: noise, and 8 % of the day patches become night."""
    was_dark = x.mean((1, 2, 3), keepdim=True) < 0.16
    x = (x + torch.randn_like(x) * rnd(0, 1, 1, 1, 1) * torch.where(was_dark, 0.008, 0.04)).clamp(0, 1)
    return torch.where(sometimes(0.08) & ~was_dark, night(x), x)


def more(chance, use, own, patches, extra, info, work):
    """How often each slot is shown. NDISPark: 0.7 of one camera, 30 % of it dark, half of those free."""
    light = np.r_[np.full(own, 255.0), brightness(extra)][use]
    for busy in (0, 1):
        dark = (light < 40) & (info[use, 3] == busy)
        chance[dark] = 0.15 / dark.sum()
        day = (use >= own) & (light >= 40) & (info[use, 3] == busy)
        chance[day] = 0.35 / day.sum()
    chance[use >= own] *= 0.7
    file = os.path.join(work, "brightness.npy")
    if not os.path.exists(file):
        np.save(file, np.concatenate([brightness(patches[a:a + 4000]) for a in range(0, own, 4000)]))
    chance[(use < own) & (np.r_[np.load(file), np.full(len(extra), 255.0)][use] < 40)] *= 4   # our real dark slots
    return chance


def join(work, *seeds):
    nets = [torch.load(os.path.join(work, f"night_0_{s}.pt"), weights_only=True) for s in seeds]
    torch.save({"recipe": NIGHT_RECIPE, "nets": nets}, NIGHT_WEIGHTS)
    print(f"{len(seeds)} net(s) -> {NIGHT_WEIGHTS}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("ndis", "train", "join"):
        sys.exit(__doc__)
    if sys.argv[1] == "train":
        base.train(*sys.argv[2:6], Net=NightNet, finish=finish, more=more, name="night")
    else:
        {"ndis": ndis, "join": join}[sys.argv[1]](*sys.argv[2:])
