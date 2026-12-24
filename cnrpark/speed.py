"""Team 6 - speed of every method on this computer, CPU only, from picture file to number of free slots.

All methods take turns on the same tuning pictures, so other work on the computer hits them equally.
Close other programs first and plug in the charger: the first line shows how busy the computer is.

E fast, F and G need more or less work depending on the picture, so look at the mean. They are faster on tuning pictures
than on new cameras (the networks know those cameras): use test_list.txt for their real speed. Timing chooses nothing.

  python speed.py DATA_FOLDER test_list.txt [NUMBER_OF_PICTURES [METHODS]]        METHODS for example: baseline,F,G
"""
import os
import sys
import time

import numpy as np
from ultralytics import YOLO

from expert import load_expert
from method_a import MODEL, count_free, detect, read_image, read_list, slots_of
from method_b import busy_slots
from method_c import CONF, COVER, SIZE, WEAK, busy_system
from method_d import busy_final
from method_e import busy_night, load_all
from method_e_fast import busy_fast, load_fast
from method_f import busy_lot
from method_g import busy_any_light, load_both, warm_up


def main(root, list_file, number=24, only=None):
    paths = read_list(list_file)
    paths = [paths[i] for i in np.linspace(0, len(paths) - 1, int(number)).astype(int)]
    slots, model, nets, fast = slots_of(root, paths), YOLO(MODEL), load_all(), load_fast()
    both, expert = load_both(), load_expert()
    methods = {
        "baseline": lambda im, s: count_free(s, detect(model, im, 640, 0.25)),
        "A": lambda im, s: count_free(s, detect(model, im, SIZE, CONF)),
        "B": lambda im, s: (~busy_slots(s, detect(model, im, SIZE, CONF), "rescue", COVER)).sum(),
        "C": lambda im, s: (~busy_system(im, s, detect(model, im, SIZE, WEAK))).sum(),
        "D": lambda im, s: (~busy_final(im, s, detect(model, im, SIZE, WEAK), nets[0])).sum(),
        "E": lambda im, s: (~busy_night(im, s, detect(model, im, SIZE, WEAK), nets)).sum(),
        "E fast": lambda im, s: (~busy_fast(im, s, lambda: detect(model, im, SIZE, WEAK), fast)).sum(),
        "F": lambda im, s: (~busy_lot(im, s, both[0], expert)).sum(),
        "G": lambda im, s: (~busy_any_light(im, s, both, expert)).sum(),
    }
    if only:
        methods = {m: methods[m] for m in only.split(",")}
    warm_up(read_image(root, paths[0]), slots[paths[0].split("/")[-2]], both, expert)
    names, times = list(methods), {m: [] for m in methods}
    print(f"computer load at start: {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores (a quiet computer is below 2)")
    for n, p in enumerate([paths[0]] + paths):                       # the first round is warm-up
        for m in names[n % len(names):] + names[:n % len(names)]:                      # another method starts each time
            start = time.perf_counter()
            methods[m](read_image(root, p), slots[p.split("/")[-2]])
            if n:
                times[m].append(time.perf_counter() - start)
    first = names[0]                                                  # every method is compared with the first one
    print(f"{len(paths)} pictures, load at end: {os.getloadavg()[0]:.1f}\nmethod    median ms    mean ms    FPS (mean)    fastest-slowest ms    times {first} (mean)")
    for m in names:
        t = 1000 * np.array(times[m])
        print(f"{m:<8} {np.median(t):9.0f} {t.mean():10.0f} {1000 / t.mean():13.1f}    {t.min():6.0f} - {t.max():<6.0f} "
              f"{t.mean() / (1000 * np.mean(times[first])):12.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:5])
