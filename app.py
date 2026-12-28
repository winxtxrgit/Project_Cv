"""Team 6 - Gradio Web App for Parking Occupancy Detection (CPU).

Uses the EXACT SAME processing module (`src/parking_system.py`) as `run_system.py`.
Supports:
  - Single Image inspection (upload image + camera CSV / JSON / camera preset)
  - Side-by-Side Comparison (Official Baseline vs Final Improved System)
  - Video file & Live Webcam processing
  - Shareable link via `--share`

Usage:
    python app.py
    python app.py --share
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.parking_system import (
    ParkingDetector,
    draw_predictions,
    load_slots_from_csv,
    load_slots_from_json,
)

DATA_DIR = ROOT / "data" / "CNRPark-EXT"
SLOTS_DIR = ROOT / "assets" / "camera_slots"

MODE_LABELS = {
    "Final System (CLAHE + YOLO11n@1024 + Overlap 1-to-1 + Classical Filter)": "final",
    "Official Baseline (YOLO11n@640 + Centre Point)": "baseline",
    "Standalone Classical CV (Sobel + Canny + LBP + LAB)": "classical_logreg",
}


@lru_cache(maxsize=4)
def get_detector(mode: str) -> ParkingDetector:
    return ParkingDetector(mode=mode, device="cpu")


def resolve_slots(camera_preset: str, slot_file: Optional[str], img_w: int, img_h: int):
    if slot_file:
        path = Path(slot_file)
        if path.suffix.lower() == ".json":
            return load_slots_from_json(path)
        return load_slots_from_csv(path, img_w=img_w, img_h=img_h)

    if camera_preset and camera_preset != "None (upload file)":
        for base in (DATA_DIR, SLOTS_DIR):
            cand = base / f"{camera_preset}.csv"
            if cand.is_file():
                return load_slots_from_csv(cand, img_w=img_w, img_h=img_h)
        raise ValueError(
            f"ไม่พบไฟล์พิกัดช่องจอด {camera_preset}.csv กรุณาอัปโหลดไฟล์ .csv หรือ .json"
        )

    raise ValueError("กรุณาเลือกกล้องจากรายการ (camera1–camera9) หรืออัปโหลดไฟล์กรอบช่องจอด (.csv / .json)")


def predict_single_image(rgb: np.ndarray, camera_preset: str, slot_file: Optional[str],
                         mode_label: str, show_boxes: bool):
    if rgb is None:
        raise ValueError("กรุณาอัปโหลดภาพลานจอดรถ")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    slots = resolve_slots(camera_preset, slot_file, w, h)
    mode = MODE_LABELS[mode_label]
    detector = get_detector(mode)

    t0 = time.perf_counter()
    occ, boxes = detector.predict(bgr, slots)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(1e-3, dt_ms)

    vis = draw_predictions(bgr, slots, occ, boxes=boxes, show_boxes=show_boxes)
    free_cnt = int((occ == 0).sum())
    busy_cnt = int((occ == 1).sum())
    summary = (
        f"ว่าง (FREE): {free_cnt} ช่อง  |  มีรถ (BUSY): {busy_cnt} ช่อง  |  "
        f"รวม: {len(slots)} ช่อง  |  เวลา: {dt_ms:.0f} ms ({fps:.1f} FPS)"
    )
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), summary


def compare_baseline_vs_final(rgb: np.ndarray, camera_preset: str, slot_file: Optional[str]):
    if rgb is None:
        raise ValueError("กรุณาอัปโหลดภาพลานจอดรถ")
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    slots = resolve_slots(camera_preset, slot_file, w, h)

    det_base = get_detector("baseline")
    t0 = time.perf_counter()
    occ_b, boxes_b = det_base.predict(bgr, slots)
    dt_b = (time.perf_counter() - t0) * 1000.0
    vis_b = draw_predictions(bgr, slots, occ_b, boxes=boxes_b, show_boxes=True)

    det_fin = get_detector("final")
    t1 = time.perf_counter()
    occ_f, boxes_f = det_fin.predict(bgr, slots)
    dt_f = (time.perf_counter() - t1) * 1000.0
    vis_f = draw_predictions(bgr, slots, occ_f, boxes=boxes_f, show_boxes=True)

    free_b, free_f = int((occ_b == 0).sum()), int((occ_f == 0).sum())
    diff = abs(free_f - free_b)
    report = (
        f"Official Baseline : ว่าง {free_b}/{len(slots)} ช่อง ({dt_b:.0f} ms, {1000/max(1e-3,dt_b):.1f} FPS)\n"
        f"Final System      : ว่าง {free_f}/{len(slots)} ช่อง ({dt_f:.0f} ms, {1000/max(1e-3,dt_f):.1f} FPS)\n"
        f"ความแตกต่าง       : {diff} ช่อง"
    )
    return (
        cv2.cvtColor(vis_b, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(vis_f, cv2.COLOR_BGR2RGB),
        report,
    )


def process_video(video_path: str, camera_preset: str, slot_file: Optional[str], mode_label: str):
    if not video_path:
        raise ValueError("กรุณาอัปโหลดไฟล์วิดีโอ")
    cap = cv2.VideoCapture(video_path)
    writer = None
    out_path = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError("ไม่สามารถอ่านไฟล์วิดีโอได้")
        h, w = frame.shape[:2]
        slots = resolve_slots(camera_preset, slot_file, w, h)
        detector = get_detector(MODE_LABELS[mode_label])

        fps_in = cap.get(cv2.CAP_PROP_FPS)
        fps_out = fps_in if math.isfinite(fps_in) and fps_in > 0 else 15.0
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            out_path = tf.name
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
        if not writer.isOpened():
            raise ValueError("ไม่สามารถสร้างไฟล์วิดีโอผลลัพธ์ได้")

        n_frames = 0
        t0 = time.perf_counter()
        last_free = 0
        while ok:
            occ, boxes = detector.predict(frame, slots)
            last_free = int((occ == 0).sum())
            writer.write(draw_predictions(frame, slots, occ, boxes=boxes, show_boxes=False))
            n_frames += 1
            ok, frame = cap.read()
        elapsed = time.perf_counter() - t0
        avg_fps = n_frames / max(1e-3, elapsed)
        status = (
            f"ประมวลผลครบ {n_frames} เฟรม ({avg_fps:.1f} FPS บน CPU) | "
            f"เฟรมสุดท้าย: ว่าง {last_free}/{len(slots)} ช่อง"
        )
        return out_path, status
    except Exception:
        if out_path:
            Path(out_path).unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def discover_examples():
    candidates = [
        ("FULL_IMAGE_1000x750/SUNNY/2015-11-12/camera1/2015-11-12_0709.jpg", "camera1"),
        ("FULL_IMAGE_1000x750/OVERCAST/2015-12-18/camera6/2015-12-18_1422.jpg", "camera6"),
        ("FULL_IMAGE_1000x750/RAINY/2016-01-08/camera7/2016-01-08_1119.jpg", "camera7"),
        ("FULL_IMAGE_1000x750/SUNNY/2016-01-12/camera8/2016-01-12_1430.jpg", "camera8"),
    ]
    examples = []
    for rel, cam in candidates:
        p = DATA_DIR / rel
        if p.is_file():
            examples.append([str(p), cam])
    return examples


def build_app():
    import gradio as gr

    cam_choices = [f"camera{i}" for i in range(1, 10)] + ["None (upload file)"]
    mode_choices = list(MODE_LABELS.keys())

    with gr.Blocks(title="Team 6 - Parking Slot Counter (CNRPark+EXT)") as demo:
        gr.Markdown(
            "# Team 6: ระบบนับช่องจอดรถว่างในลานจอดที่ไม่เคยเห็น (CNRPark+EXT)\n"
            "**สีเขียว = ช่องว่าง (FREE)** · **สีแดง = มีรถ (BUSY)** · รันบน CPU ด้วยโค้ดประมวลผลชุดเดียวกับ `run_system.py`"
        )

        with gr.Row():
            camera_preset = gr.Dropdown(
                choices=cam_choices, value="camera1",
                label="เลือกกล้อง CNRPark+EXT (camera1, 6, 7 = กล้องทดสอบ)",
            )
            slot_file = gr.File(
                label="หรืออัปโหลดไฟล์พิกัดช่องจอด (.csv หรือ .json)",
                file_types=[".csv", ".json"], type="filepath",
            )
            mode_select = gr.Dropdown(
                choices=mode_choices, value=mode_choices[0],
                label="โหมดประมวลผล",
            )

        with gr.Tab("ตรวจภาพนิ่ง (Image)"):
            with gr.Row():
                in_img = gr.Image(label="ภาพลานจอดรถ", type="numpy")
                out_img = gr.Image(label="ผลลัพธ์การตรวจจับช่องจอด")
            with gr.Row():
                show_boxes = gr.Checkbox(label="แสดงกรอบรถที่ YOLO ตรวจเจอ", value=False)
                btn_run = gr.Button("นับช่องจอดว่าง", variant="primary")
            out_txt = gr.Textbox(label="สรุปจำนวนช่องและความเร็ว (CPU)")
            btn_run.click(
                predict_single_image,
                inputs=[in_img, camera_preset, slot_file, mode_select, show_boxes],
                outputs=[out_img, out_txt],
            )
            examples = discover_examples()
            if examples:
                gr.Examples(
                    examples=examples,
                    inputs=[in_img, camera_preset],
                    label="ภาพตัวอย่างจากชุดข้อมูล CNRPark+EXT",
                )

        with gr.Tab("เทียบ Baseline vs Final (Demo Day)"):
            cmp_in = gr.Image(label="อัปโหลดภาพเพื่อเปรียบเทียบ", type="numpy")
            btn_cmp = gr.Button("เปรียบเทียบ Official Baseline vs Final System", variant="primary")
            with gr.Row():
                cmp_base = gr.Image(label="Official Baseline (YOLO11n 640 + Centre)")
                cmp_fin = gr.Image(label="Final System (CLAHE + 1024 + Overlap 1-to-1 + Classical)")
            cmp_txt = gr.Textbox(label="ผลเปรียบเทียบ", lines=3)
            btn_cmp.click(
                compare_baseline_vs_final,
                inputs=[cmp_in, camera_preset, slot_file],
                outputs=[cmp_base, cmp_fin, cmp_txt],
            )

        with gr.Tab("วิดีโอ / กล้องสด (Video & Live)"):
            with gr.Row():
                vid_in = gr.Video(label="อัปโหลดไฟล์วิดีโอ", sources=["upload", "webcam"])
                vid_out = gr.Video(label="วิดีโอผลลัพธ์", format="mp4")
            btn_vid = gr.Button("ประมวลผลวิดีโอ", variant="primary")
            vid_txt = gr.Textbox(label="สถานะวิดีโอ")
            btn_vid.click(
                process_video,
                inputs=[vid_in, camera_preset, slot_file, mode_select],
                outputs=[vid_out, vid_txt],
            )

            gr.Markdown("### กล้องสด (Webcam Streaming)")
            with gr.Row():
                live_in = gr.Image(label="Webcam", sources=["webcam"], type="numpy", streaming=True)
                live_out = gr.Image(label="ผลลัพธ์แบบเรียลไทม์")
            live_txt = gr.Textbox(label="จำนวนช่องว่างสด")
            live_in.stream(
                predict_single_image,
                inputs=[live_in, camera_preset, slot_file, mode_select, show_boxes],
                outputs=[live_out, live_txt],
                stream_every=0.5,
                concurrency_limit=1,
            )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Team 6 Gradio App")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--port", type=int, default=7860, help="Local server port")
    args = parser.parse_args()
    build_app().launch(share=args.share, server_port=args.port)
