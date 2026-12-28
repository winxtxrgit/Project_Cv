# สรุปสไลด์นำเสนอ Milestone 1 (7 นาที) — ทีม 6

อ้างอิงข้อกำหนด Milestone 1 ใน `Team6_Project_Guide_TH.pdf` (หัวข้อ 9)

---

## สไลด์ 1: ภาพรวมทีม & เป้าหมายโปรเจกต์
- **หัวข้อ:** ทีม 6 — นับช่องจอดรถว่างในลานจอดที่ไม่เคยเห็น (**CNRPark+EXT**)
- **สมาชิก:** อภิสักก์ (`Kong19565`), ธนัท (`winxtxrgit`), สุรเชษฐ์ (`ten101popo`)
- **ชุดข้อมูล:** CNRPark+EXT (ODbL v1.0, 9 กล้อง, 1000×750, แดด/ครึ้ม/ฝน)
  - **กล้องปรับค่า (6 กล้อง):** `camera2, 3, 4, 5, 8, 9` (`tuning_list.txt` = 305 ภาพ)
  - **กล้องทดสอบ (3 กล้อง — ห้ามใช้ปรับค่า):** `camera1, 6, 7` (`test_list.txt` = 152 ภาพ)

## สไลด์ 2: Ground Truth (`make_gt.py`) และผล Official Baseline
- **`make_gt.py` ตรงคู่มือ 100%:**
  - `gt_tuning.csv` = **305 ภาพ / 4,441 ช่องว่าง**
  - `gt_test.csv` = **152 ภาพ / 2,944 ช่องว่าง**
- **ผล Baseline (`run_baseline.py` — YOLO11n 640 + จุดกลางกรอบ):**
  - **Tuning Set:** Error **17.2%** (12.3 FPS บน CPU)
  - **Test Set (`camera1, 6, 7`):** `cam1 = 61.6%`, `cam6 = 32.1%`, `cam7 = 23.7%` → **รวม 35.9%** (10.6 FPS)
  - **เป้าหมาย (Target = Baseline × 0.6):** **≤ 21.5%**
- **Hard Set (`hard_list.txt`):** คัด **150 ภาพ** จากกล้องปรับค่าที่ Baseline ผิด (Error บน Hard Set = **82.1%**)

## สไลด์ 3: Failure Types 3 อันดับแรก (จาก 9,882 ช่องใน Tuning Set, ผิด 780 ช่อง: FN 768 / FP 12)
1. **รถอยู่ไกล/ขนาดเล็กในแถวหลัง — 632 ช่อง (81.0%):** ย่อภาพเหลือ 640 ทำให้รถแถวหลังเหลือ ~25px จน YOLO11n มองไม่เห็น *(ภาพ `failure_2_distant_small_car.jpg`)*
2. **เงาเข้ม / กิ่งไม้บัง / แสงจ้า / ฝน — 95 ช่อง (12.2%):** คอนทราสต์ต่ำหรือกิ่งไม้บังตัวรถจน confidence ต่ำกว่า 0.25 *(ภาพ `failure_3_shadow_tree_weather.jpg`)*
3. **จุดกลางกรอบรถเยื้องนอกช่อง + รถข้างเคียงล้ำช่อง — 47 ช่อง (6.0%):** มุมเฉียง/ขอบภาพทำให้จุดกลางกรอบรถตกนอกช่องทั้งที่กรอบทับรถชัดเจน *(ภาพ `failure_1_centre_shift_oblique.jpg`)*

## สไลด์ 4: แผนการปรับปรุง 3+ วิธี และการแบ่งงาน
1. **อภิสักก์ — Improvement 1 (YOLO Settings):** ปรับ `imgsz=1024`, `conf=0.04`, `iou=0.60`, เพิ่มคลาสมอเตอร์ไซค์ `[2,3,5,7]` (คง `yolo11n.pt` เดิม) → แก้ Failure #1
2. **ธนัท — Improvement 2 (Geometry Matching):** เปลี่ยนจากจุดกลางเป็น Lower-80% Overlap + 1-to-1 Hungarian Assignment → แก้ Failure #3 (และแก้ปัญหามุมเฉียงของ `camera1`)
3. **สุรเชษฐ์ — Improvement 3 & 4 (Classical CV):** ปรับคอนทราสต์ด้วย **CIE-LAB CLAHE** + ตัวกรอง Texture/Edge (**Sobel + Canny + Uniform LBP + LAB**) พร้อมสร้างตารางเทียบ Classical ล้วน vs Pretrained Model → แก้ Failure #2 และ False Busy
