# team6: นับช่องจอดว่างบน CNR-EXT (Team 6 Project Guide, 21 ธ.ค. 2569)

งานตามคู่มือทีม 6 ฉบับใหม่ ซึ่งแทนแผน M1/M2 เดิมของ repo นี้
- โจทย์: นับช่องว่างต่อภาพ
- error = Σ|pred − true| ÷ Σtrue
- ปรับค่าได้เฉพาะกล้อง 2, 3, 4, 5, 8, 9
- กล้อง 1, 6, 7 ใช้วัดผลอย่างเดียว

## ผลตอนนี้

| ระบบ | tuning (LOCO) | test (วัดครั้งเดียวหลังแช่แข็ง) | FPS (CPU) |
|---|---|---|---|
| baseline YOLO11n (ของอาจารย์) | 17.2% | 35.9% (target 21.5%) | 18.5–22.6 |
| D กฎ overlap (classical ล้วน) | 14.6% | 24.8% | ~20 |
| C LBP + HOG + linear SVM | 5.3% | 15.9% | 9–12 |
| **C + D** | **5.1%** | **11.6%** | 9–12 |

รายละเอียด: [docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md) · [docs/MAKE_GT_EXPLAINED.md](docs/MAKE_GT_EXPLAINED.md) · [docs/METHOD_C.md](docs/METHOD_C.md) · [docs/METHOD_D.md](docs/METHOD_D.md) · [docs/CHECKIN_NOTES.md](docs/CHECKIN_NOTES.md) · [experiment_log.csv](experiment_log.csv)

## ก่อนรัน

- รันทุกคำสั่งจาก **โฟลเดอร์ราก Project_Cv** ด้วย `.venv\Scripts\python.exe` (ต้องมี ultralytics, opencv, scikit-image, scikit-learn, joblib)
- ข้อมูล: `data\CNRPark-EXT\` ต้องมี CNRPark+EXT.csv, camera1–9.csv, FULL_IMAGE_1000x750\ (`data/` ไม่อยู่ใน git)
- **ไฟล์ของอาจารย์ไม่เก็บใน git:** run_baseline.py, score.py, test_list.txt, tuning_list.txt, Team6_Project_Guide_TH.pdf (ดาวน์โหลดจาก LMS ใน Team06_ParkingSlots_CNRPark.zip) ให้ตั้งตัวแปร `$KIT` ชี้ไปที่โฟลเดอร์ `for_students` ที่แตกไว้ เช่น

```powershell
$KIT = "..\Team06_ParkingSlots_CNRPark\for_students"
.venv\Scripts\python.exe team6\make_gt.py data\CNRPark-EXT $KIT\test_list.txt team6\gt_test.csv
.venv\Scripts\python.exe $KIT\score.py team6\gt_test.csv team6\results\pred_test_methodCD.csv
```

## โครงสร้าง

| ที่อยู่ | อะไร |
|---|---|
| `make_gt.py`, `show_gt.py` | ทำคำตอบจริงจาก label / เปิดภาพพร้อมกรอบช่องว่าง |
| `gt_tuning.csv`, `gt_test.csv` | คำตอบจริงที่ได้ (4,441 / 2,944 ช่องว่าง) |
| `analysis/` | error analysis, hard set (172 ภาพจากกล้อง tuning) |
| `method_c/` | วิธี C: feature LBP/HOG + linear SVM (`model_c.joblib` ฝึกจากกล้อง 2, 3, 4, 5, 8, 9) |
| `method_d/` | วิธี D: กฎ overlap ระหว่างกรอบรถกับกรอบช่อง |
| `results/` | ไฟล์ pred ทุกตัว + ตาราง error analysis |
| `docs/` | เอกสารภาษาไทย + ภาพตัวอย่าง 6 ภาพ (`docs/img/`) |

ไฟล์ใหญ่ที่สร้างใหม่ได้ไม่เก็บใน git (`.gitignore`):
- `method_c/cache/*.npz` ราว 120 MB สร้างด้วย `build_dataset.py`
- `*.npy`, `*.pt` (yolo11n.pt โหลดเองอัตโนมัติ)
- ภาพผลลัพธ์อื่น ๆ
