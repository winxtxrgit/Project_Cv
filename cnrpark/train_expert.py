"""Team 6 - trains the last step of the expert (method F). DINOv2 itself is not changed.
Pictures and labels: cameras 2, 3, 4, 5, 8, 9 of CNRPark+EXT, and the ACPDS dataset (other car parks) ONLY.

  python train_expert.py get                       # official DINOv2-S weights -> dinov2_small.pt
  python train_expert.py look  DATA WORK ACPDS     # pictures -> features, about 8 minutes on a GPU
  python train_expert.py check DATA WORK [LIST]    # whole method F, every camera scored without its own labels
  python train_expert.py final WORK                # all six cameras -> expert_line.pt

DATA    folder of CNRPark+EXT
WORK    work folder of train_slotnet.py: patches.npy, info.npy and, for every camera C, net_C_0.pt and net_C_1.pt
        (trained with HELD = C, seeds 0 and 1)
ACPDS   folder with annotations.json and images (Marek 2021, 293 pictures of other car parks, MIT licence)

The expert should learn from the slots it will be asked about: the hard ones. A slot is hard if SlotNets that never
saw its camera are not sure about it. Dark pictures, some easy slots and the other car parks are added. Every slot is
shown as it is and also moved, as if another camera had taken the picture.
"""
import collections
import csv
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from expert import LINE, NETWORK, PIECE, RECIPE, SIZE, STRAIGHT, Dino, cut, features, load_network
from make_gt import key_from_path
from method_a import read_list
from method_d import SlotNet
from method_f import TRUST, UNSURE, lot_hint, quick_look
from run_baseline import load_slots
from train_slotnet import TUNING_CAMERAS, WEATHER

OFFICIAL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
EASY, HARD, DARK, OTHER, EXAM = range(5)                     # why a slot is looked at. EXAM is never trained on
NIGHT = 60                                                   # dark picture: mean brightness of its slots below 60
SHARE, L2 = 0.2, 6e-4                                        # weight of the other car parks; keeps the line's numbers small
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def get():
    """Download the official weights once and keep them in half precision, with the names used in expert.py."""
    file = os.path.basename(OFFICIAL)
    if not os.path.exists(file):
        print(f"downloading {OFFICIAL}")
        urllib.request.urlretrieve(OFFICIAL, file)
    old, new = torch.load(file, map_location="cpu", weights_only=True), {}
    side = SIZE // PIECE
    places = old["pos_embed"][:, 1:].view(1, 37, 37, -1).permute(0, 3, 1, 2)                   # made for 37 x 37 pieces
    new["place"] = F.interpolate(places, size=(side, side), mode="bicubic", antialias=True).flatten(2).transpose(1, 2)
    new["start"] = torch.cat([old["cls_token"] + old["pos_embed"][:, :1], old["register_tokens"]], 1)
    names = {"patch_embed.proj": "pieces", "norm": "norm"}
    for k in range(12):
        for a, b in (("norm1", "norm1"), ("norm2", "norm2"), ("attn.qkv", "qkv"), ("attn.proj", "proj"),
                     ("mlp.fc1", "fc1"), ("mlp.fc2", "fc2")):
            names[f"blocks.{k}.{a}"] = f"blocks.{k}.{b}"
        new[f"blocks.{k}.scale1"], new[f"blocks.{k}.scale2"] = old[f"blocks.{k}.ls1.gamma"], old[f"blocks.{k}.ls2.gamma"]
    for a, b in names.items():
        new[f"{b}.weight"], new[f"{b}.bias"] = old[f"{a}.weight"], old[f"{a}.bias"]
    Dino().load_state_dict(new)                                                               # stops if a part is missing
    torch.save({k: v.half().clone() for k, v in new.items()}, NETWORK)
    print(f"-> {NETWORK}")


# ---------------------------------------------------------------------------- which slots, and how they are looked at
def own_pictures(root, info):
    """Tuning pictures in the order of train_slotnet.py: (file, camera, rows of info.npy, boxes, picture name)."""
    slot_of = collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(root, "CNRPark+EXT.csv"))):
        if r["camera"] not in ("A", "B") and int(r["camera"]) in TUNING_CAMERAS:
            day, clock = r["datetime"].split("_")
            slot_of[int(r["camera"]), day, clock.replace(".", ""), WEATHER[r["weather"]]].append(int(r["slot_id"]))
    geometry, start, out = {c: {s[0]: s[1:] for s in load_slots(root, c)} for c in TUNING_CAMERAS}, 0, []
    for key in sorted(slot_of):
        camera, day, clock, weather = key
        rows = np.arange(start, start + len(slot_of[key]))
        start += len(rows)
        assert list(info[rows, 2]) == slot_of[key] and set(info[rows, 0]) == {camera}, "WORK was made from other data"
        path = f"FULL_IMAGE_1000x750/{weather}/{day}/camera{camera}/{day}_{clock}.jpg"
        out.append((os.path.join(root, path), camera, rows, np.array([geometry[camera][s] for s in slot_of[key]]), key_from_path(path)))
    return out


def quick_scores(work, info):
    """SlotNet's quick look at every tuning slot, by the two networks that never saw its camera, and its brightness."""
    patches, score, light = np.load(os.path.join(work, "patches.npy"), mmap_mode="r"), np.zeros(len(info), np.float32), np.zeros(len(info), np.float32)
    for c in sorted(TUNING_CAMERAS):
        nets = []
        for seed in (0, 1):
            net = SlotNet()
            net.load_state_dict(torch.load(os.path.join(work, f"net_{c}_{seed}.pt"), map_location="cpu", weights_only=True))
            nets.append(net.eval().to(DEVICE))
        rows = np.flatnonzero(info[:, 0] == c)
        for a in range(0, len(rows), 512):
            part = patches[rows[a:a + 512]]
            score[rows[a:a + 512]] = quick_look(nets, part, DEVICE)
            light[rows[a:a + 512]] = part[:, 16:80, 16:80].mean((1, 2, 3))
    return score, light


def acpds_pictures(root, rng, slots=10):
    """ACPDS: slots are drawn as four corners, we use the square around them. One of three pictures is kept as an exam."""
    out = []
    for part in json.load(open(os.path.join(root, "annotations.json"))).values():
        for name, rois, state in zip(part["file_names"], part["rois_list"], part["occupancy_list"]):
            boxes, busy = [], []
            for corners, o in zip((np.array(rois) * (1000, 750)).astype(np.float32), state):
                area, middle, sides = cv2.contourArea(corners), corners.mean(0), np.linalg.norm(corners - np.roll(corners, 1, 0), axis=1)
                a = 1.15 * area ** 0.5
                if a >= 24 and sides.max() ** 2 / max(area, 1) <= 3.2 and np.all(middle >= 0.4 * a) and np.all(middle <= np.array([1000, 750]) - 0.4 * a):
                    boxes.append((*(middle - a / 2), a, a))
                    busy.append(int(o))
            if boxes:
                exam = len(out) % 3 == 0
                take = np.arange(len(busy)) if exam else rng.choice(len(busy), min(slots, len(busy)), replace=False)
                out.append((os.path.join(root, "images", name), np.array(boxes)[take], np.array(busy)[take], exam))
    return out


def other_camera(rng, n):
    """Moves that make the slots of one picture look as if another camera had taken it. n matrices of 2 x 3."""
    turn, stretch, slant, mirror = rng.uniform(-0.17, 0.17), np.exp(rng.uniform(-0.22, 0.22)), rng.uniform(-0.2, 0.2), rng.choice([-1, 1])
    camera = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.array([[mirror * stretch ** 0.5, slant], [0, stretch ** -0.5]])
    zoom, shift, out = rng.uniform(0.85, 1.2), rng.uniform(-0.05, 0.05, 2), np.zeros((n, 2, 3))
    for m in out:                                                                             # plus a little for every slot
        t, z = rng.uniform(-0.08, 0.08), zoom * rng.uniform(0.94, 1.06)
        m[:, :2] = camera @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * z
        m[:, 2] = shift + rng.uniform(-0.08, 0.08, 2)
    return out


def plan(root, work, acpds):
    """Everything the expert looks at: {file: [(box, move, [row, camera, busy, kind, moved]), ...]}."""
    info, rng, todo = np.load(os.path.join(work, "info.npy")), np.random.default_rng(0), collections.defaultdict(list)
    assert set(info[:, 0]) <= TUNING_CAMERAS
    score, light = quick_scores(work, info)
    np.save(os.path.join(work, "quick.npy"), score)

    def add(file, boxes, busy, kind, moved, camera=0, rows=None):
        moves = other_camera(rng, len(boxes)) if moved else [STRAIGHT] * len(boxes)
        for i, box in enumerate(boxes):
            todo[file].append((box, moves[i], [-1 if rows is None else rows[i], camera, busy[i], kind, moved]))

    for j, (file, camera, rows, boxes, _) in enumerate(own_pictures(root, info)):
        dark = light[rows].mean() < NIGHT
        hard = dark | (np.abs(score[rows] + lot_hint(score[rows])) < UNSURE)                   # dark picture: all slots
        for moved in (0, 1, 1, 1, 1, 1):                                                      # as it is, and moved 5 times
            add(file, boxes[hard], info[rows[hard], 3], DARK if dark else HARD, moved, camera, rows[hard])
        if j % 8 == 1:                                                                        # easy slots of every 8th picture
            add(file, boxes[~hard], info[rows[~hard], 3], EASY, int(j % 16 != 1), camera, rows[~hard])
    for file, boxes, busy, exam in acpds_pictures(acpds, rng):
        add(file, boxes, busy, EXAM if exam else OTHER, int(not exam))
    return todo


def look(root, work, acpds):
    todo, net, start = plan(root, work, acpds), load_network().to(DEVICE), time.time()
    files, size = list(todo), sum(len(v) for v in todo.values())
    print(f"{size} looks at the slots of {len(files)} pictures, on {DEVICE}", flush=True)
    looks, found = np.array([t[2] for f in files for t in todo[f]], np.int32), []

    def patches(file):
        image = cv2.imread(file)
        if image is None:
            sys.exit(f"cannot read picture: {file}")
        if image.shape[1] > 1300:                                                             # ACPDS: 4000 x 3000
            image = cv2.resize(image, (1000, 750), interpolation=cv2.INTER_AREA)
        return np.stack([cut(image, box, move) for box, move, _ in todo[file]])

    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for a in range(0, len(files), 64):
            x = np.concatenate(list(pool.map(patches, files[a:a + 64])))
            for b in range(0, len(x), 64):
                part = torch.from_numpy(x[b:b + 64]).to(DEVICE).permute(0, 3, 1, 2).float() / 255
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE != "cpu"):
                    found.append(features(net, part).half().cpu().numpy())
            if a % 640 == 0:
                print(f"{a} of {len(files)} pictures, {time.time() - start:.0f} s", flush=True)
    np.save(os.path.join(work, "features.npy"), np.concatenate(found))
    np.save(os.path.join(work, "looks.npy"), looks)
    print(f"done, {time.time() - start:.0f} s")


# ---------------------------------------------------------------------------- the last step: one linear layer
def train_line(x, looks, hidden=0):
    """Logistic regression on the features. No label of the hidden camera is used. Every camera counts the same."""
    camera, busy, kind = looks[:, 1], looks[:, 2], looks[:, 3]
    cameras, weight = TUNING_CAMERAS - {hidden}, np.zeros(len(looks))
    for c in cameras:
        weight[camera == c] = 1 / (camera == c).sum() / len(cameras)
    weight[kind == OTHER] = SHARE / (kind == OTHER).sum()
    use = np.flatnonzero(weight)
    weight = torch.from_numpy(weight[use] / weight[use].mean()).float().to(DEVICE)
    target = torch.from_numpy(busy[use] * 0.96 + 0.02).float().to(DEVICE)                     # a few labels are wrong
    f = torch.from_numpy(x[use]).to(DEVICE).float()
    mean, std = f.mean(0), f.std(0) + 1e-3
    f.sub_(mean).div_(std)
    line = torch.zeros(f.shape[1] + 1, device=DEVICE, requires_grad=True)
    solver = torch.optim.LBFGS([line], max_iter=150, history_size=10, line_search_fn="strong_wolfe")

    def loss():
        solver.zero_grad()
        wrong = F.binary_cross_entropy_with_logits(f @ line[:-1] + line[-1], target, reduction="none")
        total = (wrong * weight).mean() + L2 * (line[:-1] ** 2).sum()
        total.backward()
        return total
    solver.step(loss)
    line = line.detach()
    return (line[:-1] / std).cpu(), (line[-1] - (line[:-1] * mean / std).sum()).cpu()


def answer(x, rows, line):
    return (torch.from_numpy(x[rows]).float() @ line[0] + line[1]).numpy()


def load_work(work):
    info, score, looks = (np.load(os.path.join(work, f"{n}.npy")) for n in ("info", "quick", "looks"))
    return info, score, looks, np.load(os.path.join(work, "features.npy"), mmap_mode="r")


def check(root, work, list_file=None):
    """The whole method F on every tuning picture. SlotNets and expert never saw the labels of the picture's camera."""
    info, quick, looks, x = load_work(work)
    in_use = np.isin(looks[:, 3], (HARD, DARK)) & (looks[:, 4] == 0)
    expert = np.zeros(len(info))
    for c in sorted(TUNING_CAMERAS):
        rows = np.flatnonzero(in_use & (looks[:, 1] == c))
        expert[looks[rows, 0]] = answer(x, rows, train_line(x, looks, c))
    exam = np.flatnonzero(looks[:, 3] == EXAM)
    exam_wrong = ((answer(x, exam, train_line(x, looks)) > 0) != looks[exam, 2]).sum()
    names, wanted = [], set(map(key_from_path, read_list(list_file))) if list_file else None
    lines = {"quick look only": [], "+ whole-lot hint": [], "+ expert, no hint": [], "method F: all three": []}
    asked = 0
    for _, camera, rows, _, name in own_pictures(root, info):
        if wanted is not None and name not in wanted:
            continue
        s, free = quick[rows], (info[rows, 3] == 0).sum()
        unsure = np.abs(s + lot_hint(s)) < UNSURE
        helped = s + TRUST * np.where(unsure, expert[rows], 0)
        asked += unsure.sum()
        names.append((camera, free))
        for text, total in zip(lines, (s, s + lot_hint(s), helped, helped + lot_hint(helped))):
            lines[text].append((abs((total <= 0).sum() - free), ((total > 0) != info[rows, 3]).sum()))
    camera, free = np.array(names).T
    print(f"{len(camera)} pictures, {free.sum()} free slots, expert asked {asked / len(camera):.2f} times per picture\n"
          f"{'':22s} count error    wrong slots   count errors of camera " + " ".join(f"{c:>4d}" for c in sorted(TUNING_CAMERAS)))
    for text, wrong in lines.items():
        e, w = np.array(wrong).T
        print(f"{text:22s} {e.sum():4d} = {100 * e.sum() / free.sum():.3f} %   {w.sum():6d}" + " " * 25 + " ".join(f"{e[camera == c].sum():4d}" for c in sorted(TUNING_CAMERAS)))
    print(f"expert alone on ACPDS exam pictures (another car park): {exam_wrong} of {len(exam)} slots wrong")


def final(work):
    _, _, looks, x = load_work(work)
    weight, bias = train_line(x, looks)
    torch.save({"recipe": RECIPE, "weight": weight, "bias": bias}, LINE)
    print(f"trained on cameras {sorted(set(looks[:, 1].tolist()) - {0})} and ACPDS -> {LINE}")


if __name__ == "__main__":
    stages = {"get": (get, 0, 0), "look": (look, 3, 3), "check": (check, 2, 3), "final": (final, 1, 1)}
    if len(sys.argv) < 2 or sys.argv[1] not in stages or not stages[sys.argv[1]][1] <= len(sys.argv) - 2 <= stages[sys.argv[1]][2]:
        sys.exit(__doc__)
    stages[sys.argv[1]][0](*sys.argv[2:])
