"""Team 6 - trains SlotNet (method D). Uses pictures and labels of cameras 2, 3, 4, 5, 8, 9 ONLY.

  python train_slotnet.py cut   DATA_FOLDER WORK_FOLDER       # cut every labelled slot (needs about 2.5 GB)
  python train_slotnet.py train WORK_FOLDER HELD SEED STEPS   # HELD = camera to hide (0 = hide none)
  python train_slotnet.py join  WORK_FOLDER 0 1 2             # nets trained with HELD 0 -> slotnet.pt

Hiding one camera at a time shows how the net does on a camera it has never seen. All choices were made with
these hidden-camera results. The net that is used was trained with HELD = 0 (all six cameras).
"""
import collections
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from method_d import PATCH, RECIPE, SPAN, VIEWS, WEIGHTS, SlotNet, cut_patch, view
from run_baseline import load_slots

TUNING_CAMERAS = {2, 3, 4, 5, 8, 9}                 # never 1, 6, 7
WEATHER = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}
BATCH = 192


def cut(root, work):
    os.makedirs(work, exist_ok=True)
    pictures = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(root, "CNRPark+EXT.csv"))):
        if r["camera"] in ("A", "B") or int(r["camera"]) not in TUNING_CAMERAS:
            continue
        day, clock = r["datetime"].split("_")
        key = int(r["camera"]), day, clock.replace(".", ""), WEATHER[r["weather"]]
        pictures[key].append((int(r["slot_id"]), int(r["occupancy"])))
    keys = sorted(pictures)
    start = np.cumsum([0] + [len(pictures[k]) for k in keys])
    n = int(start[-1])
    patches = np.lib.format.open_memmap(os.path.join(work, "patches.npy"), "w+", np.uint8, (n, PATCH, PATCH, 3))
    info = np.zeros((n, 4), np.int32)               # camera, picture number, slot id, occupancy
    slots = {c: {s[0]: s[1:] for s in load_slots(root, c)} for c in TUNING_CAMERAS}

    def one(j):
        cam, day, clock, weather = keys[j]
        path = os.path.join(root, "FULL_IMAGE_1000x750", weather, day, f"camera{cam}", f"{day}_{clock}.jpg")
        image = cv2.imread(path)
        if image is None:
            sys.exit(f"cannot read picture: {path}")
        for i, (slot, busy) in enumerate(pictures[keys[j]], start[j]):
            patches[i], info[i] = cut_patch(image, *slots[cam][slot]), (cam, j, slot, busy)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, range(len(keys))))
    np.save(os.path.join(work, "info.npy"), info)
    print(f"{len(keys)} pictures, {n} slots")


def distort(x, finish=None):
    """Make each patch look like another camera or another day: zoom, tilt, mirror, stains, leaves,
    blur, light, glare, haze, shadow."""
    n, dev = len(x), x.device

    def rnd(a, b, *shape):
        return torch.rand(n, *shape, device=dev) * (b - a) + a

    def sometimes(p):
        return torch.rand(n, 1, 1, 1, device=dev) < p
    zoom, stretch, turn = rnd(0.85, 1.4) / SPAN, rnd(0.85, 1.18), rnd(-0.22, 0.22)
    mirror = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    move = torch.zeros(n, 2, 3, device=dev)
    move[:, 0, 0], move[:, 0, 1] = zoom * stretch * turn.cos() * mirror, -zoom * turn.sin() + rnd(-0.12, 0.12)
    move[:, 1, 0], move[:, 1, 1] = zoom * turn.sin() * mirror, zoom / stretch * turn.cos() + rnd(-0.12, 0.12)
    move[:, 0, 2], move[:, 1, 2] = rnd(-0.12, 0.12), rnd(-0.12, 0.12)
    x = F.grid_sample(x, F.affine_grid(move, (n, 3, PATCH, PATCH), align_corners=False), align_corners=False,
                      padding_mode="border")
    def noise(rows, cols, mode="bilinear"):
        return F.interpolate(torch.randn(n, 1, rows, cols, device=dev), size=PATCH, mode=mode)
    # wet or dry stains on the road: big blobs, darker or brighter
    k = int(np.random.randint(3, 8))
    stain = torch.sigmoid(rnd(8, 40, 1, 1, 1) * (noise(k, k, "bicubic") - rnd(0, 1, 1, 1, 1)))
    x = x * (1 + stain * torch.where(sometimes(0.65), rnd(-0.55, -0.1, 1, 1, 1), rnd(0.1, 0.5, 1, 1, 1)) * sometimes(0.3))
    # leaves and twigs in front of free AND busy slots, so "rough" alone does not mean "car"
    area = torch.sigmoid(12 * (noise(3, 3, "bicubic") - rnd(-0.6, 0.6, 1, 1, 1)))
    cols = int(np.random.randint(18, 48))
    leaves = (noise(max(2, int(cols * np.random.uniform(0.3, 1))), cols) > rnd(-0.1, 0.7, 1, 1, 1)).float() * area
    colour = torch.stack([rnd(0.05, 0.5), rnd(0.15, 0.6), rnd(0.2, 0.75)], 1)[:, :, None, None] * (1 + 0.5 * noise(24, 24))
    leaves = leaves * sometimes(0.25) * rnd(0.6, 1, 1, 1, 1)
    x = x * (1 - leaves) + colour.clamp(0, 1) * leaves
    small = F.interpolate(x, size=int(np.random.randint(22, 70)), mode="bilinear")            # far slot: few pixels
    x = torch.where(sometimes(0.35), F.interpolate(small, size=PATCH, mode="bilinear"), x)
    x = x.clamp(1e-3, 1) ** rnd(0.6, 1.6, 1, 1, 1) * rnd(0.7, 1.35, 1, 1, 1) * rnd(0.9, 1.1, 3, 1, 1)
    line = torch.linspace(-1, 1, PATCH, device=dev)
    yy, xx = torch.meshgrid(line, line, indexing="ij")
    far = (xx - rnd(-1, 1, 1, 1)) ** 2 + (yy - rnd(-1, 1, 1, 1)) ** 2
    glare = torch.exp(-far / (2 * rnd(0.1, 0.5, 1, 1) ** 2))[:, None]
    x = x + glare * rnd(0.4, 1.5, 1, 1, 1) * sometimes(0.12)
    haze = rnd(0, 0.6, 1, 1, 1) * sometimes(0.15)
    x = x * (1 - haze) + haze * rnd(0.5, 0.9, 1, 1, 1)
    angle = rnd(0, 6.28, 1, 1)
    shadow = torch.sigmoid(20 * (xx * angle.cos() + yy * angle.sin() - rnd(-0.7, 0.7, 1, 1)))[:, None]
    x = x * (1 - shadow * rnd(0.2, 0.65, 1, 1, 1) * sometimes(0.25))
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * rnd(0, 1.4, 1, 1, 1)
    if finish:                                                                                # method E: train_night.py
        return finish(x, rnd, sometimes)
    return (x + torch.randn_like(x) * rnd(0, 0.04, 1, 1, 1)).clamp(0, 1)


def to_tensor(patches, dev):
    return torch.from_numpy(patches).to(dev).permute(0, 3, 1, 2).float() / 255


def train(work, held, seed, steps, Net=SlotNet, finish=None, more=None, name="net"):
    held, seed, steps = int(held), int(seed), int(steps)
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    patches = np.load(os.path.join(work, "patches.npy"), mmap_mode="r")
    info = np.load(os.path.join(work, "info.npy"))
    assert set(info[:, 0]) <= TUNING_CAMERAS
    own, extra = len(info), patches[:0]
    if more:                                                                                  # method E: more slots
        extra, extra_info = np.load(os.path.join(work, "extra.npy")), np.load(os.path.join(work, "extra_info.npy"))
        info = np.r_[info, extra_info]
    use, hidden = np.flatnonzero(info[:, 0] != held), np.flatnonzero(info[:, 0] == held)
    size = collections.Counter(info[use, 0].tolist())
    chance = np.array([1 / size[c] for c in info[use, 0].tolist()])                           # each camera counts the same
    if more:
        chance = more(chance, use, own, patches, extra, info, work)
    order = np.random.choice(use, steps * BATCH, p=chance / chance.sum())
    net = Net().to(dev).train()
    for p in net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": net.body.parameters()}, {"params": net.fc.parameters()}], 1.5e-3, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [1.5e-3, 6e-3], total_steps=steps, pct_start=0.15)
    smooth = {k: v.detach().clone() for k, v in net.state_dict().items()}                     # running mean of the weights

    def load(s):
        i = np.sort(order[s * BATCH:(s + 1) * BATCH])
        if more:
            return np.concatenate([patches[i[i < own]], extra[i[i >= own] - own]]), info[i, 3]
        return patches[i], info[i, 3]
    start = time.time()
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(load, s) for s in range(min(6, steps))]
        for s in range(steps):
            x, y = jobs.pop(0).result()
            if s + 6 < steps:
                jobs.append(pool.submit(load, s + 6))
            y = torch.from_numpy(y).to(dev).float() * 0.96 + 0.02                             # a few labels are wrong
            loss = F.binary_cross_entropy_with_logits(net(distort(to_tensor(x, dev), finish)), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            plan.step()
            if s % 4 == 0:
                for k, v in net.state_dict().items():
                    if v.is_floating_point():
                        smooth[k].lerp_(v, 1 - min(0.98, (s + 1) / (s + 40)))
                    else:
                        smooth[k].copy_(v)
            if s % 100 == 0:
                print(f"held {held} seed {seed}: step {s}/{steps} loss {loss.item():.3f} {time.time() - start:.0f} s", flush=True)
    net.load_state_dict(smooth)
    net.eval()
    torch.save({k: v.cpu() for k, v in smooth.items()}, os.path.join(work, f"{name}_{held}_{seed}.pt"))
    if len(hidden):
        score = []
        with torch.no_grad():
            for a in range(0, len(hidden), 768):
                x = to_tensor(patches[hidden[a:a + 768]], dev)
                score.append(sum(net(view(x.flip(3) if m else x, span)) for span, m in VIEWS).cpu().numpy() / len(VIEWS))
        score, y = np.concatenate(score), info[hidden, 3]
        np.save(os.path.join(work, f"{name}_score_{held}_{seed}.npy"), np.c_[hidden, score])
        print(f"HIDDEN camera {held}: {len(y)} slots, wrong {100 * ((score > 0) != y).mean():.2f} % "
              f"(missed cars {int(((score <= 0) & (y == 1)).sum())}, false cars {int(((score > 0) & (y == 0)).sum())})", flush=True)


def join(work, *seeds):
    nets = [torch.load(os.path.join(work, f"net_0_{s}.pt"), weights_only=True) for s in seeds]
    torch.save({"recipe": RECIPE, "nets": nets}, WEIGHTS)
    print(f"{len(seeds)} net(s) -> {WEIGHTS}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("cut", "train", "join"):
        sys.exit(__doc__)
    {"cut": cut, "train": train, "join": join}[sys.argv[1]](*sys.argv[2:])
