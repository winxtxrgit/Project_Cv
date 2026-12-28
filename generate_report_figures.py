"""Generate publication-quality charts and Before-vs-After comparison images for the Final Report."""

import csv
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from make_gt import parse_image_key
from src.parking_system import ParkingDetector, draw_predictions, load_slots_from_csv

DATA_ROOT = ROOT / "data" / "CNRPark-EXT"
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_ablation_chart():
    methods = [
        "Official Baseline\n(YOLO11n 640\n+ Centre)",
        "Classical Rule\n(Canny+Sobel\nZero ML)",
        "Classical CV\n(Features+LogReg\nNo YOLO)",
        "+Imp 1\nYOLO11n@1024\nconf=0.04",
        "+Imp 2\nLower-Body\nOverlap 1-to-1",
        "+Imp 3\nClassical\nLAB-CLAHE",
        "+Imp 4 (Final)\n+ Classical\nLow-Conf Filter",
    ]
    tuning_err = [17.2, 23.4, 8.8, 2.5, 1.8, 1.7, 1.6]
    test_err = [35.9, 23.8, 11.5, 9.0, 4.4, 4.0, 4.2]
    fps_vals = [10.6, 21.7, 24.1, 7.8, 7.7, 6.3, 6.1]

    x = np.arange(len(methods))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), gridspec_kw={"height_ratios": [2.2, 1.1]})

    b1 = ax1.bar(x - width / 2, tuning_err, width, label="Tuning Set (Cameras 2,3,4,5,8,9 — 305 imgs)", color="#4C78A8")
    b2 = ax1.bar(x + width / 2, test_err, width, label="Unseen Test Set (Cameras 1,6,7 — 152 imgs)", color="#E45756")
    ax1.axhline(21.5, color="#2E7D32", linestyle="--", linewidth=1.8, label="Target Error <= 21.5% (Baseline x 0.6)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylabel("Free-Slot Counting Error (%) — Lower is Better", fontsize=10)
    ax1.set_title("Team 6 (CNRPark+EXT): Incremental Error Reduction Across Methods", fontsize=12.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.5)
    ax1.set_ylim(0, 42)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    b3 = ax2.bar(x, fps_vals, width=0.45, color="#54A24B")
    for bar in b3:
        h = bar.get_height()
        ax2.annotate(f"{h:.1f} FPS", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("CPU Speed (FPS)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=8.5)
    ax2.set_ylim(0, 29)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "ablation_comparison.png", dpi=160)
    plt.close()


def make_per_camera_chart():
    cams = ["camera1\n(Oblique Angle)", "camera6\n(Trees + Distant)", "camera7\n(Wide Multi-Row)", "ALL TEST\n(152 Images)"]
    baseline = [61.6, 32.1, 23.7, 35.9]
    classical = [18.9, 9.1, 9.1, 11.5]
    imp1 = [20.9, 8.3, 2.4, 9.0]
    imp2 = [5.1, 6.3, 2.5, 4.4]
    imp3 = [5.6, 5.5, 1.9, 4.0]
    final = [5.4, 5.8, 2.1, 4.2]

    x = np.arange(len(cams))
    w = 0.14
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    series = [
        ("Baseline (640+Centre)", baseline, "#9E9E9E"),
        ("Classical CV (LogReg)", classical, "#F58518"),
        ("+Imp1 (1024, conf=0.04)", imp1, "#72B7B2"),
        ("+Imp2 (Overlap 1-to-1)", imp2, "#4C78A8"),
        ("+Imp3 (LAB-CLAHE)", imp3, "#54A24B"),
        ("Final (+Classical Filter)", final, "#E45756"),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        offset = (idx - 2.5) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}", xy=(b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2)

    ax.axhline(21.5, color="#2E7D32", linestyle="--", linewidth=1.6, label="Target <= 21.5%")
    ax.set_ylabel("Error (%)", fontsize=10)
    ax.set_title("Per-Camera Error on Unseen Test Set (Cameras 1, 6, 7)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cams, fontsize=9.5)
    ax.set_ylim(0, 70)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=3, fontsize=8.2, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_camera_test_error.png", dpi=160)
    plt.close()


def make_before_after_panels():
    det_base = ParkingDetector(mode="baseline", device="cpu")
    det_final = ParkingDetector(mode="final", device="cpu")

    gt_test = {r["item"]: int(r["true"]) for r in csv.DictReader(open("gt_test.csv", encoding="utf-8"))}
    samples = [
        ("FULL_IMAGE_1000x750/SUNNY/2015-11-12/camera1/2015-11-12_1139.jpg", "before_after_camera1.jpg"),
        ("FULL_IMAGE_1000x750/OVERCAST/2015-12-18/camera6/2015-12-18_1422.jpg", "before_after_camera6.jpg"),
        ("FULL_IMAGE_1000x750/SUNNY/2016-01-12/camera7/2016-01-12_1447.jpg", "before_after_camera7.jpg"),
    ]
    for rel, out_name in samples:
        img_path = DATA_ROOT / rel
        if not img_path.is_file():
            # Fallback to first available image of that camera in test_list.txt
            cam_tag = rel.split("/")[-2]
            for line in open("test_list.txt", encoding="utf-8"):
                if f"/{cam_tag}/" in line:
                    rel = line.strip()
                    img_path = DATA_ROOT / rel
                    break
        item, csv_cam, _ = parse_image_key(rel)
        cam = int(csv_cam)
        img = cv2.imread(str(img_path))
        slots = load_slots_from_csv(DATA_ROOT / f"camera{cam}.csv", img.shape[1], img.shape[0])
        true_free = gt_test.get(item, -1)

        occ_b, box_b = det_base.predict(img, slots)
        occ_f, box_f = det_final.predict(img, slots)
        fb, ff = int((occ_b == 0).sum()), int((occ_f == 0).sum())

        vis_b = draw_predictions(img, slots, occ_b, boxes=box_b, show_boxes=False)
        vis_f = draw_predictions(img, slots, occ_f, boxes=box_f, show_boxes=False)

        cv2.rectangle(vis_b, (0, 0), (vis_b.shape[1], 36), (30, 30, 30), -1)
        cv2.putText(vis_b, f"BASELINE | {item} | True Free={true_free} | Pred={fb} (|err|={abs(fb-true_free)})",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 200, 255), 2, cv2.LINE_AA)

        cv2.rectangle(vis_f, (0, 0), (vis_f.shape[1], 36), (20, 45, 25), -1)
        cv2.putText(vis_f, f"FINAL SYSTEM | {item} | True Free={true_free} | Pred={ff} (|err|={abs(ff-true_free)})",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 255, 140), 2, cv2.LINE_AA)

        panel = np.hstack([cv2.resize(vis_b, (700, 525)), cv2.resize(vis_f, (700, 525))])
        cv2.imwrite(str(FIG_DIR / out_name), panel, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"Saved {out_name}: True={true_free}, Baseline={fb}, Final={ff}")


if __name__ == "__main__":
    make_ablation_chart()
    make_per_camera_chart()
    make_before_after_panels()
    print("All report figures generated successfully.")
