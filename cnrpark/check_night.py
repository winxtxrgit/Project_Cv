"""Team 6 - checks methods F and G in the dark on the tuning cameras. Every camera is scored without its own labels.

  python check_night.py DATA WORK [CAMERA ...]

DATA   folder of CNRPark+EXT
WORK   work folder after "train_expert.py look", and for every camera C also night_C_0.pt, a night network that never
       saw C (python train_night.py train WORK C 0 600)

real   every tuning picture with at least one dark slot (mean brightness 1.5 to 40 of 255)
made   8 day pictures of every camera, made dark here: little light, three lamps, sensor noise. The slots then have a
       mean brightness of 40, 20 or 8

Pictures without dark slots are left out: F and G give the same answer there.
Method G looks with two different night networks. Here one night network does both looks, so that only one night
network per camera has to be trained.
"""
import os
import sys

import cv2
import numpy as np
import torch

from expert import load_network
from method_a import open_picture
from method_d import SlotNet
from method_e import BLACK, DARK, NightNet, brightness
from method_e_fast import join_layers
from method_f import busy_lot
from method_g import busy_any_light
from train_expert import load_work, own_pictures, train_line
from train_slotnet import TUNING_CAMERAS

LEVELS, MADE = (40, 20, 8), 8                        # brightness of the made pictures, day pictures per camera
LAMP = np.array([0.28, 0.62, 1.0])                   # warm light, in the order blue, green, red
FULL = {40: 900.0, 20: 1500.0, 8: 4500.0}            # a darker picture gets less grain, or nothing would be left of it
Y, X = np.mgrid[0:750, 0:1000].astype(np.float32)


def make_night(image, boxes, level, rng):
    """The same recipe as our self-made exam pictures, with the lamps at random places."""
    day = (image / 255.0) ** 2.2
    day = 0.85 * day + 0.15 * cv2.GaussianBlur(day, (0, 0), 40)                               # no hard shadows at night
    light = np.zeros((750, 1000, 3)) + np.array([1.15, 0.95, 0.8]) * rng.uniform(0.10, 0.16)  # a little light from the sky
    glow = np.zeros((750, 1000), np.float32)
    for _ in range(3):
        x, y, size = rng.uniform(0, 1000), rng.uniform(80, 700), rng.uniform(110, 190)        # where the lamp lights the ground
        far = ((X - x) / (size * 1.5)) ** 2 + ((Y - y) / size) ** 2
        light += (rng.uniform(0.7, 1.1) / (1 + far) ** 1.7)[..., None] * LAMP
        if rng.random() < 0.6:                                                                # the lamp itself is in the picture
            far = np.hypot(X - (x + rng.uniform(-60, 60)), Y - (y - rng.uniform(80, 250)))
            glow += (3.0 * np.exp(-(far / 7) ** 2) + 0.25 * np.exp(-far / 22)).astype(np.float32)
    scene = (0.55 * day + 0.45 * day.mean(2, keepdims=True)) * light                          # colours fade in the dark
    parts = [(slice(max(0, int(y)), int(y + h)), slice(max(0, int(x)), int(x + w))) for x, y, w, h in boxes]
    grain, fixed = rng.normal(0, 1, scene.shape), rng.normal(0, 1, scene.shape)
    stains = np.stack([cv2.resize(rng.normal(0, 1, (250, 334)).astype(np.float32), (1000, 750)) for _ in range(3)], 2)

    def photo(gain):
        p = scene * gain + glow[..., None] * LAMP * min(1, 0.25 + level / 50)
        p = p + (0.8 * grain * np.sqrt(np.maximum(p, 0) * FULL[level]) + 1.1 * fixed + 1.3 * stains) / FULL[level]
        return np.round(255 * np.clip(cv2.GaussianBlur(p, (0, 0), 0.6), 0, 1) ** (1 / 2.2)).astype(np.uint8)
    low, high = 1e-4, 40.0
    for _ in range(11):                                                                       # find the wanted brightness
        gain = (low * high) ** 0.5
        out = photo(gain)
        mean = np.mean([out[p].mean() for p in parts])
        low, high = (low, gain) if mean > level else (gain, high)
        if abs(mean - level) < 0.03 * level:
            break
    return cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)


def read_net(kind, work, name):
    net = kind()
    net.load_state_dict(torch.load(os.path.join(work, name), map_location="cpu", weights_only=True))
    return join_layers(net.eval())


def main(root, work, *cameras):
    info, _, looks, x = load_work(work)
    patches = np.load(os.path.join(work, "patches.npy"), mmap_mode="r")
    pictures, network, results = own_pictures(root, info), load_network(), []
    for c in map(int, cameras or sorted(TUNING_CAMERAS)):
        expert = network, dict(zip(("weight", "bias"), train_line(x, looks, c)))              # its last step without camera c
        day = [read_net(SlotNet, work, f"net_{c}_{seed}.pt") for seed in (0, 1)]
        both = day, [read_net(NightNet, work, f"night_{c}_0.pt")] * 2
        own = [(file, rows, boxes, brightness(patches[rows[0]:rows[-1] + 1])) for file, camera, rows, boxes, _ in pictures if camera == c]
        jobs = [(p, None) for p in own if ((p[3] >= BLACK) & (p[3] < DARK)).any()]
        bright = [p for p in own if p[3].min() > 60]
        jobs += [(bright[int(i)], level) for i in np.linspace(0, len(bright) - 1, MADE) for level in LEVELS]
        for (file, rows, boxes, light), level in jobs:
            image, slots = open_picture(file), [(0, *map(float, b)) for b in boxes]
            if level:
                image = make_night(image, boxes, level, np.random.default_rng([level, int(rows[0])]))
            free = int((info[rows, 3] == 0).sum())
            f, g = (~busy_lot(image, slots, day, expert)).sum(), (~busy_any_light(image, slots, both, expert)).sum()
            results.append((level or 0, light.mean() < DARK, free, abs(f - free), abs(g - free)))
        print(f"camera {c} done", flush=True)
    level, dark, free, f, g = np.array(results, int).T
    print("pictures                                    number   free slots   counted wrong: F      G")
    for text, use in [("real, at least one dark slot", level == 0), ("real, the whole picture is dark", (level == 0) & (dark == 1)),
                      *((f"made dark, brightness {k}", level == k) for k in LEVELS), ("made dark, all", level > 0)]:
        print(f"{text:42s} {use.sum():7d} {free[use].sum():12d} {f[use].sum():18d} {g[use].sum():6d}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
