"""Gradio demo for one camera with slot polygons in source-pixel coordinates.

Image tab: one frame. Live and video tabs: every frame, with per-slot smoothing over time.
"""
import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from baseline_demo import CNR_IMAGE, OUT, PKLOT_IMAGE
from system import system

DEMO = Path(__file__).resolve().parents[1] / "demo/acpds"


def read_regions(filename):
    if not filename:
        raise ValueError("กรุณาเลือกไฟล์ JSON ของกล้องนี้")
    regions = json.loads(Path(filename).read_text())
    if not isinstance(regions, list) or not regions:
        raise ValueError("JSON ต้องมีรายการช่องจอด")
    slots = []
    for i, region in enumerate(regions, 1):
        pts = np.asarray(region["points"], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError(f"พิกัดช่อง {i} ไม่ถูกต้อง")
        if cv2.contourArea(pts) < 1:
            raise ValueError(f"พื้นที่ช่อง {i} ต้องมากกว่าศูนย์")
        slots.append((region.get("id", i), pts.astype(int).tolist(), None))
    return slots


def annotate(frame, slots, smoother=None):
    start = time.perf_counter()
    occupied = system().frame_states(frame, slots)
    if smoother is not None:
        occupied = smoother.update(occupied)
    fps = 1 / max(1e-6, time.perf_counter() - start)
    result = frame.copy()
    for (sid, points, _), state in zip(slots, occupied):
        polygon = np.asarray(points, np.int32)
        color = (60, 195, 65) if state else (50, 80, 230)
        cv2.polylines(result, [polygon], True, color, 2)
        cv2.putText(result, str(sid), tuple(polygon[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    free = len(slots) - int(sum(occupied))
    return result, f"ว่าง {free} ช่อง · มีรถ {len(slots) - free} ช่อง · {fps:.1f} FPS (CPU)"


def image_demo(rgb, regions):
    if rgb is None:
        raise ValueError("กรุณาเลือกภาพ")
    frame, counts = annotate(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), read_regions(regions))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), counts


def live_demo(rgb, regions, smoother):
    """One webcam frame. The smoother lives in gr.State, so each browser tab has its own."""
    if rgb is None:
        return None, "", smoother
    if not regions:  # the webcam can start before the JSON is chosen
        return rgb, "กรุณาเลือกไฟล์กรอบช่องจอด (.json) ก่อน", smoother
    if smoother is None:
        smoother = system().new_smoother()
    frame, counts = annotate(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), read_regions(regions), smoother)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), counts, smoother


def video_demo(path, regions):
    slots = read_regions(regions)
    if not path:
        raise ValueError("กรุณาเลือกวิดีโอ")
    smoother = system().new_smoother()
    capture = cv2.VideoCapture(path)
    writer = None
    target = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError("อ่านวิดีโอไม่ได้")
        fps = capture.get(cv2.CAP_PROP_FPS)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            target = f.name
        writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps if math.isfinite(fps) and fps > 0 else 25, frame.shape[1::-1])
        if not writer.isOpened():
            raise ValueError("เปิดตัวเขียนวิดีโอไม่ได้")
        while ok:
            output, counts = annotate(frame, slots, smoother)
            writer.write(output)
            ok, frame = capture.read()
    except Exception:
        if target:
            Path(target).unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return target, counts


def build():
    import gradio as gr
    with gr.Blocks(title="Parking at a new place") as app:
        gr.Markdown("# ตรวจช่องจอดรถ\nเลือกกรอบช่องจอดของกล้องให้ตรงกับความละเอียดภาพ · แดง = ว่าง · เขียว = มีรถ"
                    f"\n\nระบบ: {system().describe()}")
        regions = gr.File(label="กรอบช่องจอด (.json)", file_types=[".json"], type="filepath")
        with gr.Tab("ภาพ"):
            image = gr.Image(label="ภาพจากกล้อง", type="numpy")
            button = gr.Button("ตรวจภาพ")
            result = gr.Image(label="สถานะรายช่อง")
            counts = gr.Textbox(label="จำนวนช่อง")
            button.click(image_demo, [image, regions], [result, counts])
            pairs = [(PKLOT_IMAGE, OUT / "pklot_regions.json"), (CNR_IMAGE, OUT / "cnr_regions.json")]
            # M2 own test set (ACPDS, MIT): images resized to 2000x1500 with matching slot JSON
            pairs += [(p, p.with_suffix(".json")) for p in sorted(DEMO.glob("*.jpg"))]
            examples = [[str(path), str(region)] for path, region in pairs
                        if path.is_file() and region.is_file()]
            if examples:
                gr.Examples(examples, inputs=[image, regions], label="ตัวอย่างพร้อมกรอบช่องจอด")
        with gr.Tab("กล้องสด"):
            live = gr.Image(label="กล้อง", sources=["webcam"], type="numpy", streaming=True)
            live_result = gr.Image(label="ผลรายเฟรม")
            live_counts = gr.Textbox(label="จำนวนช่อง (smooth ตามเวลา)")
            smoother = gr.State(None)
            live.stream(live_demo, [live, regions, smoother], [live_result, live_counts, smoother],
                        stream_every=0.5, concurrency_limit=1)
            regions.change(lambda: None, None, smoother)  # new camera file -> fresh history
        with gr.Tab("วิดีโอ"):
            video = gr.Video(label="ไฟล์วิดีโอ", sources=["upload", "webcam"])
            run = gr.Button("ตรวจทุกเฟรม")
            output = gr.Video(label="ผลการตรวจ", format="mp4")
            status = gr.Textbox(label="จำนวนช่องในเฟรมสุดท้าย")
            run.click(video_demo, [video, regions], [output, status])
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    build().launch(share=parser.parse_args().share)
