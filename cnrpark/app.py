"""Team 6 - Gradio app: one parking picture in, coloured slots and the number of free slots out.

It calls open_picture() and busy_lot(), the same code that method_f.py uses for the score.
It reads only cameraN.csv (where the slots are), never the label file.

Usage:  python app.py [DATA_FOLDER]      then open http://127.0.0.1:7860
DATA_FOLDER holds camera1.csv ... camera9.csv. Default: demo_data (also has a few example pictures).
"""
import glob
import os
import sys
import time

import cv2
import gradio as gr
import numpy as np

from expert import ask_expert, load_expert
from method_a import open_picture
from method_d import slot_light
from method_e import DARK
from method_f import busy_lot, load_quick
from run_baseline import load_slots

HERE = os.path.dirname(os.path.abspath(__file__))
FREE, BUSY = (60, 180, 60), (60, 60, 220)        # BGR: green, red (same as the guide)
CAMERAS = [f"camera{n}" for n in range(1, 10)]


def paint(image, slots, busy):
    out = image.copy()
    for full in (True, False):                   # first a transparent fill, then the borders
        layer = out.copy()
        for (_, x, y, w, h), b in zip(slots, busy):
            a, c = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(layer, a, c, BUSY if b else FREE, -1 if full else 2)
        out = cv2.addWeighted(layer, 0.3, out, 0.7, 0) if full else layer
    return out


def make_app(root):
    nets, expert, blank, some = load_quick(), load_expert(), np.zeros((750, 1000, 3), np.uint8), load_slots(root, 1)[:9]
    busy_lot(blank, some, nets, expert)                                # warm-up, so the first click is not slow
    ask_expert(blank, some, expert)

    def count(path, camera):
        if not path:
            raise gr.Error("กรุณาเลือกภาพก่อน")
        if not camera:
            raise gr.Error("กรุณาเลือกกล้องให้ตรงกับภาพ")
        try:
            image = open_picture(path)           # same reader as the scoring script
        except ValueError as problem:
            raise gr.Error(f"ใช้ภาพนี้ไม่ได้ ต้องเป็นภาพ .jpg หรือ .png สัดส่วน 4:3 ที่ไฟล์สมบูรณ์ ({str(problem).rsplit(': ', 1)[0]})")
        if image.std() < 1:
            raise gr.Error("ภาพนี้เป็นสีเดียวทั้งภาพ มองไม่เห็นลานจอด")
        slots = load_slots(root, int(camera.replace("camera", "")))
        start = time.perf_counter()
        busy = busy_lot(image, slots, nets, expert)
        seconds = time.perf_counter() - start
        free = int((~busy).sum())
        text = (f"# ว่าง {free} ช่อง\nจากทั้งหมด {len(slots)} ช่อง · มีรถ {len(slots) - free} ช่อง · "
                f"ใช้เวลา {seconds:.2f} วินาที (CPU)")
        if slot_light(image, slots) < DARK:
            text += "\n\n⚠️ **ภาพมืด** ตัวเลขนี้มีโอกาสผิดมากกว่าภาพกลางวัน ควรดูด้วยตาอีกครั้ง"
        return cv2.cvtColor(paint(image, slots, busy), cv2.COLOR_BGR2RGB), text

    examples = [[p, p.split(os.sep)[-2]] for p in
                sorted(glob.glob(os.path.join(HERE, "demo_data", "FULL_IMAGE_1000x750", "*", "*", "*", "*.jpg")),
                       key=lambda p: p.split(os.sep)[-2])]
    with gr.Blocks(title="Team 6 - Free parking slots") as app:
        gr.Markdown("## นับช่องจอดว่าง · Team 6\nเลือกภาพและกล้องที่ถ่ายภาพนั้น แล้วกดนับ · **เขียว = ว่าง · แดง = มีรถ**")
        with gr.Row():
            with gr.Column(scale=2):
                picture = gr.Image(label="ภาพลานจอดรถ", type="filepath", sources=["upload", "clipboard"])
                camera = gr.Dropdown(CAMERAS, value=None, label="กล้อง (บอกตำแหน่งช่องจอด)")
                button = gr.Button("นับช่องว่าง", variant="primary")
            with gr.Column(scale=3):
                answer = gr.Markdown("# —")
                result = gr.Image(label="ผลลัพธ์", interactive=False)
        if examples:
            gr.Examples(examples, [picture, camera], label="ภาพตัวอย่าง (กดแล้วกด “นับช่องว่าง”)")
        button.click(count, [picture, camera], [result, answer], api_name="count")
    return app


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "demo_data")
    if not os.path.exists(os.path.join(folder, "camera1.csv")):
        sys.exit(f"camera1.csv not found in {folder}\n{__doc__}")
    make_app(folder).launch()
