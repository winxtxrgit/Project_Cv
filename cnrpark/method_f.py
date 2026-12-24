"""Team 6 - method F: a quick look at every slot, a careful look at the few unsure ones. YOLO boxes are not used.

  1. Quick look.     Two SlotNets of method D look at every slot once. Mean score, above 0 = car.
  2. Whole-lot hint. In a nearly full car park an unsure slot is probably taken, in an empty one probably free.
                     So every slot gets a small push from the OTHER slots of the same picture. Sure slots do not care.
  3. Second opinion. Slots that are still unsure (about 1 of 40) are shown to the expert (expert.py). Its score is
                     added, and the hint is worked out again.

One picture in, one answer out: nothing is remembered from other pictures and no label is read.

  python method_f.py DATA_FOLDER test_list.txt pred_test_f.csv
"""
import csv
import sys
import time

import numpy as np
import torch

from expert import ask_expert, load_expert
from make_gt import key_from_path
from method_a import read_image, read_list, slots_of
from method_d import VIEWS, cut_patch, load_nets, view
from method_e_fast import join_layers

HINT = 0.45      # how strong the whole-lot hint is      } chosen on hidden tuning cameras; values around them
SHARP = 1.6      # turns a score into a chance           } are about as good, see experiment_log.csv
UNSURE = 2.5     # a score between -2.5 and 2.5 goes to the expert
TRUST = 1.5      # how much the expert's score counts


def quick_look(nets, patches, device="cpu"):
    """Mean of two looks: network 1 sees the slot as it is, network 2 mirrored and with a little more around it."""
    x = torch.from_numpy(patches).to(device).permute(0, 3, 1, 2).float() / 255
    total = 0
    with torch.inference_mode():
        for net, (span, mirrored) in zip(nets, VIEWS):
            seen = view(x.flip(3) if mirrored else x, span)
            total = total + net(seen.contiguous(memory_format=torch.channels_last))
    return total.cpu().numpy() / len(VIEWS)


def lot_hint(score):
    """Push from the other slots: 0 if half of them look busy, positive if more, negative if fewer."""
    chance = 1 / (1 + np.exp(-np.clip(SHARP * score, -30, 30)))
    others = (chance.sum() - chance + 1) / (len(chance) + 1)               # share of busy slots without this one
    return HINT * np.log(others / (1 - others))


def busy_lot(image, slots, nets, expert):
    """True = busy, for every slot. Used by scoring and by the app."""
    score = quick_look(nets, np.stack([cut_patch(image, *s[1:]) for s in slots]))
    unsure = np.flatnonzero(np.abs(score + lot_hint(score)) < UNSURE)
    if len(unsure):
        score[unsure] += TRUST * ask_expert(image, [slots[i] for i in unsure], expert)
    return score + lot_hint(score) > 0


def load_quick():
    return [join_layers(net) for net in load_nets()[:len(VIEWS)]]


def main(root, list_file, out_file):
    paths = read_list(list_file)
    slots, nets, expert = slots_of(root, paths), load_quick(), load_expert()
    first = paths[0].split("/")[-2]
    busy_lot(read_image(root, paths[0]), slots[first], nets, expert)                                      # warm-up
    ask_expert(read_image(root, paths[0]), slots[first][:2], expert)
    rows, seconds = [], []
    for p in paths:
        image, cam_slots = read_image(root, p), slots[p.split("/")[-2]]
        start = time.perf_counter()
        busy = busy_lot(image, cam_slots, nets, expert)
        seconds.append(time.perf_counter() - start)
        rows.append([key_from_path(p), int((~busy).sum())])
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "pred"])
        writer.writerows(rows)
    ms = 1000 * np.mean(seconds)
    print(f"{len(rows)} pictures -> {out_file}   mean {ms:.0f} ms per picture ({1000 / ms:.1f} FPS)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
