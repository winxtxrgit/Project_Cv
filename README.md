# Team 6 · นับช่องจอดรถว่างในลานจอดที่ไม่เคยเห็น (CNRPark+EXT)

**Computer Vision 312-3305** · Team Project (หัวข้อที่ 6: Parking Slots — CNRPark+EXT)
อ้างอิงคู่มือทางการ `Team6_Project_Guide_TH.pdf` (ฉบับ 21 ธ.ค. 2026)

## สรุปผลลัพธ์หลัก (CPU-only, ไม่มี GPU)

ระบบใช้โมเดลฐาน **`yolo11n.pt` ตัวเดียวกับ Baseline ทางการ** (ไม่ได้อัปเกรดขนาดโมเดล) โดยเลือกพารามิเตอร์และฝึกตัวจำแนก Classical CV **เฉพาะบนกล้องปรับค่า (`camera2, 3, 4, 5, 8, 9`) เท่านั้น** ก่อนนำมาวัดผลด้วย `score.py` ฉบับทางการบน **กล้องทดสอบที่ไม่เคยเห็น (`camera1, 6, 7` จำนวน 152 ภาพ)**

| ระบบ / ขั้นตอนการปรับปรุง | Tuning Error (305 ภาพ) | Hard Set (150 ภาพ) | Test `cam1` | Test `cam6` | Test `cam7` | **Test ALL (152 ภาพ)** | ลด Error จาก Baseline | ความเร็ว CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official Baseline** (`run_baseline.py`, YOLO11n 640 + centre) | 17.2% | 82.1% | 61.6% | 32.1% | 23.7% | **35.9%** | — *(เป้า ≤ 21.5%)* | 10.6 FPS |
| **Classical CV ล้วน (Rule-Based)**: Canny + Sobel (ไม่ใช้ ML) | 23.4% | 49.0% | 27.1% | 21.7% | 23.6% | **23.8%** | −33.7% | 21.7 FPS |
| **Classical CV ล้วน (Features + LogReg)**: Sobel+Canny+LBP+LAB | 8.8% *(9.7% LOCO)* | 24.9% | 18.9% | 9.1% | 9.1% | **11.5%** | **−68.0%** | **24.1 FPS** |
| **+Imp 1: YOLO11n Settings** (`imgsz=1024, conf=0.04, iou=0.60`) | 2.5% | 8.7% | 20.9% | 8.3% | 2.4% | **9.0%** | **−74.9%** | 7.8 FPS |
| **+Imp 2: Geometry Matching** (Lower-80% Overlap + 1-to-1 Hungarian) | 1.8% | 6.2% | **5.1%** | 6.3% | 2.5% | **4.4%** | **−87.7%** | 7.7 FPS |
| **+Imp 3: Classical LAB-CLAHE** (`clipLimit=2.0, grid=8×8`) | 1.7% | 6.1% | 5.6% | **5.5%** | **1.9%** | **4.0%** | **−88.9%** | 6.3 FPS |
| **+Imp 4: Final System** (+Classical Low-Conf Texture Verifier) | **1.6%** | **6.1%** | 5.4% | 5.8% | 2.1% | **4.2%** | **−88.3%** | 6.1 FPS |

> **ผ่านเป้าหมาย (≤ 21.5%) อย่างขาดลอย:** ลด Error บนกล้องที่ไม่เคยเห็นจาก **35.9% → 4.2%** (ลดลง **88.3%** หรือผิดน้อยลงเกือบ **9 เท่า**) โดยรันบน CPU ได้ ~6–7 FPS และโค้ดประมวลผลชุดเดียว (`src/parking_system.py`) ถูกใช้ทั้งใน CLI (`run_system.py`) และเว็บแอป Gradio (`app.py`)

![กราฟเปรียบเทียบผลแต่ละขั้นตอน](docs/figures/ablation_comparison.png)

---

## สมาชิกกลุ่มและการแบ่งความรับผิดชอบ

| ชื่อ-นามสกุล | GitHub | ความรับผิดชอบหลัก (ทุกคนอธิบายได้ทั้งระบบ) |
|---|---|---|
| **นาย อภิสักก์ คงภักดี** | [Kong19565](https://github.com/Kong19565) | Ground Truth (`make_gt.py`), Failure Analysis + Hard Set, **Improvement 1** (YOLO11n Resolution & Confidence Tuning) |
| **นาย ธนัท จงธีรธนโชติ** | [winxtxrgit](https://github.com/winxtxrgit) | **Improvement 2** (Lower-Body Overlap + 1-to-1 Hungarian Matching), Architecture & Gradio Web App (`app.py`) |
| **นาย สุรเชษฐ์ นรขุน** | [ten101popo](https://github.com/ten101popo) | **Improvement 3 & 4** (Classical CV: LAB-CLAHE, Sobel/Canny/LBP/LAB Features & Low-Conf Verifier), Classical vs Model Comparison, Final Report & Testing |

---

## โครงสร้างไฟล์ใน Repository

```text
Project_Cv/
├── make_gt.py                   # สร้างไฟล์ Ground Truth (gt_tuning.csv=4,441, gt_test.csv=2,944)
├── run_baseline.py              # [ห้ามแก้] Baseline ทางการของอาจารย์ (YOLO11n)
├── score.py                     # [ห้ามแก้] สคริปต์ให้คะแนนทางการของอาจารย์
├── tuning_list.txt              # รายชื่อภาพปรับค่า 305 ภาพ (กล้อง 2, 3, 4, 5, 8, 9)
├── test_list.txt                # [ห้ามแก้] รายชื่อภาพทดสอบ 152 ภาพ (กล้อง 1, 6, 7)
├── hard_list.txt                # Hard Set 150 ภาพยากจากกล้องปรับค่า
├── experiment_log.csv           # บันทึกการทดลองทุกครั้ง (ทั้งที่ keep และ drop)
├── analyze_failures.py          # วิเคราะห์จุดพังของ Baseline และสร้าง Failure Gallery
├── train_classical.py           # ฝึกโมเดล Classical CV เฉพาะกล้องปรับค่า (2, 3, 4, 5, 8, 9)
├── run_system.py                # รันระบบสุดท้ายกับรายการภาพใดก็ได้ (พร้อมรับ Hidden Test Set)
├── app.py                       # เว็บแอป Gradio (ใช้ src/parking_system.py ชุดเดียวกับ run_system.py)
├── src/
│   └── parking_system.py        # โมดูลประมวลผลกลาง (Single Source of Truth)
├── models/
│   └── classical_slot_clf.joblib # โมเดล Classical CV ขนาด ~10 KB (ฝึกจากกล้อง 2,3,4,5,8,9 เท่านั้น)
├── tests/
│   └── test_occupancy.py        # Unit tests (8 กรณีทดสอบ)
├── docs/
│   ├── Final_Report_Team6.md    # รายงานฉบับสมบูรณ์ (ครบทั้ง 8 หัวข้อ + Deployment Design + AI Note)
│   ├── Final_Report_Team6.pdf   # ไฟล์ PDF สำหรับส่งใน Persevere LMS
│   ├── M1_Summary.md            # สรุปสไลด์นำเสนอ Milestone 1
│   ├── Oral_Defense_Guide.md    # แนวคำถาม-คำตอบสำหรับสอบปากเปล่ารายบุคคล
│   └── figures/                 # กราฟ, ภาพ Before-After และ Failure Gallery
└── requirements.txt             # รายการแพ็กเกจ Python สำหรับรันบนโน้ตบุ๊ก CPU
```

---

## วิธีติดตั้งและรันบนโน้ตบุ๊กที่ไม่มี GPU (CPU-only)

### 1. ติดตั้งสภาพแวดล้อม Python (แนะนำ Python 3.11)

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# หรือ macOS / Linux
# source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. ดาวน์โหลดชุดข้อมูล CNRPark+EXT (ไม่ขึ้น Git ตามกฎวิชา)

ดาวน์โหลด 2 ไฟล์จาก http://cnrpark.it/ (ODbL v1.0) แล้วแตกไฟล์วางไว้ที่ `data/CNRPark-EXT/`:
- `CNRPark+EXT.csv` (18.1 MB)
- `CNR-EXT_FULL_IMAGE_1000x750.tar` (1.1 GB)

```text
data/CNRPark-EXT/
├── CNRPark+EXT.csv
├── camera1.csv ... camera9.csv
└── FULL_IMAGE_1000x750/SUNNY|OVERCAST|RAINY/<วันที่>/camera1..9/<วันที่_เวลา>.jpg
```

### 3. สร้าง Ground Truth และตรวจตัวเลขให้ตรงคู่มือ

```bash
python make_gt.py data/CNRPark-EXT tuning_list.txt gt_tuning.csv
# -> Wrote 305 rows -> gt_tuning.csv | total free slots = 4,441

python make_gt.py data/CNRPark-EXT test_list.txt gt_test.csv
# -> Wrote 152 rows -> gt_test.csv   | total free slots = 2,944
```

### 4. รัน Baseline ทางการ และระบบสุดท้าย (พร้อมตรวจคะแนนด้วย `score.py`)

```bash
# 4.1 Baseline ทางการ (ห้ามแก้ไฟล์)
python run_baseline.py data/CNRPark-EXT test_list.txt outputs/pred_baseline_test.csv
python score.py gt_test.csv outputs/pred_baseline_test.csv

# 4.2 ระบบสุดท้ายของทีม (ใช้โค้ดเดียวกันรองรับชุดทดสอบซ่อนวัน Demo Day โดยไม่อ่านไฟล์ label ใดๆ)
python run_system.py data/CNRPark-EXT test_list.txt outputs/pred_final_test.csv
python score.py gt_test.csv outputs/pred_final_test.csv

# สามารถเลือกโหมดอื่นเพื่อรันซ้ำตารางทดลองได้:
# --mode baseline | classical_rule | classical_logreg | yolo_tuned | yolo_overlap | yolo_overlap_clahe | final
```

### 5. เปิดเว็บแอป Gradio (เดโมสด / แชร์ลิงก์)

```bash
python app.py            # เปิดในเครื่องที่ http://127.0.0.1:7860
python app.py --share    # สร้างลิงก์สาธารณะชั่วคราวสำหรับ Demo Day
```

รองรับ 3 แท็บ: **ตรวจภาพนิ่ง**, **เทียบ Official Baseline vs Final System แบบคู่กัน**, และ **ประมวลผลวิดีโอ / กล้องสด (Webcam)**

### 6. รัน Unit Tests และการฝึก Classical Model ซ้ำ

```bash
pytest -v
python train_classical.py data/CNRPark-EXT tuning_list.txt
```

---

## เอกสารประกอบการส่งงาน

- **รายงานฉบับสมบูรณ์:** [docs/Final_Report_Team6.md](docs/Final_Report_Team6.md) (และไฟล์ PDF `docs/Final_Report_Team6.pdf`)
- **บันทึกการทดลอง:** [experiment_log.csv](experiment_log.csv)
- **สไลด์ / สรุป Milestone 1:** [docs/M1_Summary.md](docs/M1_Summary.md)
- **คู่มือเตรียมสอบปากเปล่ารายบุคคล:** [docs/Oral_Defense_Guide.md](docs/Oral_Defense_Guide.md)

## อ้างอิงชุดข้อมูล (Licence: ODbL v1.0)

> Amato, G., Carrara, F., Falchi, F., Gennaro, C., Meghini, C., & Vairo, C. (2017). Deep learning for decentralized parking lot occupancy detection. *Expert Systems with Applications*, 72, 327–334. https://doi.org/10.1016/j.eswa.2016.10.055
