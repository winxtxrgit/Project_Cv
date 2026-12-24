"""Team 6 - method G: method F, but slots in the dark get their quick look from the night networks of method E.

  1. Quick look.     Normal light: the two SlotNets of method F. Dark slot (mean brightness 1.5 to 40 of 255): two
                     night networks of method E. They remove sensor noise first and stretch the contrast more.
  2. Whole-lot hint. As in method F.
  3. Second opinion. As in method F: only slots that are still unsure are shown to the expert.

A picture without dark slots gets exactly the answer of method F.
One picture in, one answer out: nothing is remembered from other pictures and no label is read.

  python method_g.py DATA_FOLDER test_list.txt pred_test_g.csv
"""
import csv
import sys
import time

import numpy as np

from expert import ask_expert, load_expert
from make_gt import key_from_path
from method_a import read_image, read_list, slots_of
from method_d import VIEWS, cut_patch
from method_e import BLACK, DARK, brightness, load_night
from method_e_fast import join_layers
from method_f import TRUST, UNSURE, load_quick, lot_hint, quick_look


def look_by_light(nets, patches):
    """The quick look of method F, by the day networks or by the night networks. nets = load_both()."""
    day, night = nets
    light = brightness(patches)
    dark = (light >= BLACK) & (light < DARK)
    score = np.zeros(len(patches), np.float32)
    if (~dark).any():
        score[~dark] = quick_look(day, patches[~dark])
    if dark.any():
        score[dark] = quick_look(night, patches[dark])
    return score


def busy_any_light(image, slots, nets, expert):
    """True = busy, for every slot. Used by scoring and by the app."""
    score = look_by_light(nets, np.stack([cut_patch(image, *s[1:]) for s in slots]))
    unsure = np.flatnonzero(np.abs(score + lot_hint(score)) < UNSURE)
    if len(unsure):
        score[unsure] += TRUST * ask_expert(image, [slots[i] for i in unsure], expert)
    return score + lot_hint(score) > 0


def load_both():
    return load_quick(), [join_layers(net) for net in load_night()[:len(VIEWS)]]


def warm_up(image, slots, nets, expert):
    """The first run of a network is slow. Run all of them once, so times are fair and the first click is quick."""
    busy_any_light(image, slots, nets, expert)
    quick_look(nets[1], np.stack([cut_patch(image, *s[1:]) for s in slots]))
    ask_expert(image, slots[:2], expert)


def main(root, list_file, out_file):
    paths = read_list(list_file)
    slots, nets, expert = slots_of(root, paths), load_both(), load_expert()
    warm_up(read_image(root, paths[0]), slots[paths[0].split("/")[-2]], nets, expert)
    rows, seconds = [], []
    for p in paths:
        image, cam_slots = read_image(root, p), slots[p.split("/")[-2]]
        start = time.perf_counter()
        busy = busy_any_light(image, cam_slots, nets, expert)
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
