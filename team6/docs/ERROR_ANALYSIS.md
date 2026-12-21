# Team 6 · Error analysis of the baseline (for Milestone 1)

Done 21 ธ.ค. 2569 on the **tuning set only** (cameras 2, 3, 4, 5, 8, 9 · 305 images). Cameras 1, 6, 7 were not used.
Baseline = instructor's `run_baseline.py` (YOLO11n, car/bus/truck, slot busy if a car-box centre is inside the slot box).
Labels come from `analysis/quick_gt_check.py` (totals match the guide: 305 images / 4,441 free). The team still has to write its own `make_gt.py`.

Reproduce (from the Project_Cv root; `$KIT` = folder with the instructor's files, see [team6/README.md](../README.md)):

```powershell
.venv\Scripts\python.exe team6\analysis\error_analysis.py data\CNRPark-EXT $KIT\tuning_list.txt team6\results\error_analysis 30
```

Outputs: `results/error_analysis/images.csv` (1 row per image), `results/error_analysis/slots.csv` (1 row per slot per image, 9,882 rows), 30 worst images `results/error_analysis/NN_<item>.jpg` (สร้างใหม่ได้ด้วยสคริปต์ ไม่ได้เก็บใน git)
(green = correct · **red = car there but counted FREE** · orange = free but counted BUSY · blue = YOLO car boxes + centre dots).

## 1. Numbers

Error = Σ|pred−true| / Σtrue. Signed = Σ(pred−true); positive means the baseline says "free" too often.

| Group | Images | True free | Σ\|err\| | Error | Signed | Missed car (slot said free, car there) | Wrongly busy |
|---|---|---|---|---|---|---|---|
| camera2 | 51 | 149 | 9 | 6.0% | +7 | 8 | 1 |
| camera3 | 51 | 474 | 73 | 15.4% | +73 | 73 | 0 |
| camera4 | 50 | 806 | 156 | 19.4% | +156 | 156 | 0 |
| camera5 | 51 | 1,078 | 249 | 23.1% | +249 | 250 | 1 |
| camera8 | 50 | 1,268 | 216 | 17.0% | +212 | 217 | 5 |
| camera9 | 52 | 666 | 63 | 9.5% | +59 | 64 | 5 |
| SUNNY | 138 | 2,008 | 451 | 22.5% | +445 | 452 | 7 |
| OVERCAST | 88 | 1,229 | 153 | 12.4% | +151 | 152 | 1 |
| RAINY | 79 | 1,204 | 162 | 13.5% | +160 | 164 | 4 |
| 07–09 h | 79 | 2,040 | 54 | 2.6% | +48 | 51 | 3 |
| 10–12 h | 95 | 838 | 342 | 40.8% | +340 | 343 | 3 |
| 13–15 h | 93 | 1,105 | 285 | 25.8% | +283 | 287 | 4 |
| 16–18 h | 38 | 458 | 85 | 18.6% | +85 | 87 | 2 |
| **ALL** | **305** | **4,441** | **766** | **17.2%** | **+756** | **768** | **12** |

What the numbers say:
- **98% of slot errors are missed cars** (768 of 780). The baseline almost never invents a car; it fails to see cars, so it over-counts free slots.
- Miss rate among occupied slots by row: **far/back row 34.3%** (541 of 1,578) · middle rows 4.0% (94 of 2,357) · near row 8.8% (133 of 1,506).
- SUNNY has the highest miss rate: 18.3% of occupied slots vs OVERCAST 9.4%, RAINY 12.1%. Late morning (10–12 h) is the worst time: sun glare and hard shadows. Mornings look good mostly because the lot is still empty.
- Slots missed most often: cam5 slot 305 (27 images), cam8 329 (27), cam9 327 (25), cam3 191 (24), cam4 304 (24), cam5 300 (24). All are in the back row, except 191 and 193, which sit behind a tree.

## 2. Top-3 failure types (counted on all 768 missed-car slots)

I split them by where the slot is and how much of the slot the best YOLO box covers (`best_car_cover` in slots.csv), then checked the 30 worst images by eye.

| # | Failure type | Slot errors | Share | Example images |
|---|---|---|---|---|
| 1 | **Small, distant cars in the back row not detected.** The cars are ~30×40 px and YOLO11n at 640 px input misses them, worse with sun glare. | **541** (478 with no box at all) | 70% | [img/fail1_far_row_camera8_2016-01-12_1430.jpg](img/fail1_far_row_camera8_2016-01-12_1430.jpg) (22 missed, almost the whole back row) · `02_camera5_2016-01-13_1220.jpg` (สร้างใหม่ได้ด้วยสคริปต์ ไม่ได้เก็บใน git) (21 missed) |
| 2 | **Cars in the middle/near rows hidden by trees and branches, or washed out by glare and shadow.** Nothing is detected. | **~157** (76 middle + 81 near, no box) | 20% | [img/fail2_trees_camera4_2015-11-12_1146.jpg](img/fail2_trees_camera4_2015-11-12_1146.jpg) (slots 191, 193 under a tree) · `12_camera4_2016-01-12_1519.jpg` (สร้างใหม่ได้ด้วยสคริปต์ ไม่ได้เก็บใน git) (slot 193, tree + backlight) |
| 3 | **Car is detected but its centre falls outside the slot box.** Big near cars are cut by the image bottom edge or seen at an angle, so the box centre lands between two slots. | **~70** (35 box covers ≥30% of slot, 19+18 partly) | 9% | [img/fail3_centre_outside_camera8_2016-02-12_1509.jpg](img/fail3_centre_outside_camera8_2016-02-12_1509.jpg) (bottom row, 2 slots) · `05_camera8_2016-02-12_1034.jpg` (สร้างใหม่ได้ด้วยสคริปต์ ไม่ได้เก็บใน git) (same 2 bottom slots) |
| – | Rest: partial boxes in the far row (61), false "busy" (12, e.g. cam9 slot 219 and cam8 slots 255/280: a car from the next slot or a passing car) | ~73 | 9% | – |

Types 1 and 2 are counted exactly from slots.csv. The type 2 and 3 split between trees, glare and geometry is approximate, judged by eye on the 30 images. For M1, the team should re-check ~20 of them by hand.

## 3. Hard-set candidates

`analysis/hard_set_candidates.txt` lists all **172 tuning images where the baseline count is wrong** (|pred−true| ≥ 1), sorted worst first, in the same path format as tuning_list.txt. `analysis/hard_set_candidates_with_error.csv` gives each image's true/pred/error.
By camera: cam4 35, cam8 33, cam9 33, cam3 32, cam5 31, cam2 8. **100 images have error ≥ 3**, so the top 100 lines can serve as a stricter hard set.

## 4. Proposed improvement methods (fit §8 rules: ≥1 classical, YOLO settings = 1 method only, no bigger model, CPU, tune on cams 2,3,4,5,8,9 only)

| For failure | Method | Type | How to measure |
|---|---|---|---|
| 1 distant cars | **A. YOLO settings:** larger input `imgsz` (960/1280) + lower `conf` (0.1–0.25). Counts as our single "settings" method. | settings | error on tuning + hard set, per camera, and FPS (bigger imgsz is slower) |
| 1 distant cars | **B. Back-row tiling:** crop the back-row band of each camera (from cameraN.csv slot rows), upscale ×2, run YOLO on the crop, merge boxes. | pipeline | same; also miss rate of far-row slots (now 34.3%) |
| 2 trees / glare | **C. Classical per-slot occupancy check:** for slots YOLO calls free, compute edge density / LBP / colour variance of the slot patch (after CLAHE for glare) against the empty-slot appearance, and train a small classifier (e.g. HOG/LBP + SVM) on patches from tuning cameras or PKLot. | **classical** | error on tuning + share of the 157 "no box" mid/near misses fixed, without new false-busy |
| 3 centre outside | **D. Overlap rule instead of centre-in-box:** slot busy if a car box covers ≥ t of the slot (or contains the car's bottom-centre point). Choose t on tuning cameras. | **classical** (geometry) | error on tuning; check that wrongly-busy (now 12) does not go up |

Suggested owners (one per person, for the oral exam): A+B, C, D; the team decides. Log every run in `team6/experiment_log.csv`.
If one method is pure YOLO settings, B (tiling) must be shown as a separate change in the pipeline, not as another setting.

## Caveats

- Labels come from my quick check, not the team's make_gt.py. The totals match the guide exactly.
- The weather comes from the folder name (SUNNY/OVERCAST/RAINY); the hour comes from the file name.
- Nothing has been tuned yet. These are proposals, and cameras 1/6/7 must stay untouched until the final measurement.
