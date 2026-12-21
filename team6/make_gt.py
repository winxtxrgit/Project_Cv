# make_gt.py : สร้างไฟล์คำตอบจริง (ground truth) ของทีม 6
# คำตอบจริงของ 1 ภาพ = จำนวนแถวใน CNRPark+EXT.csv ของกล้องนั้น เวลานั้น ที่ occupancy = 0 (ช่องว่าง)
#
# วิธีใช้:  python make_gt.py DATA_FOLDER LIST_FILE OUT_FILE
# ตัวอย่าง: python make_gt.py ..\Project_Cv\data\CNRPark-EXT for_students\test_list.txt gt_test.csv
# ผลลัพธ์:  ไฟล์ csv หัวตาราง item,true เช่น camera1_2015-11-12_0709,31  (ใช้กับ score.py ได้ทันที)

import sys
import os
import csv

data_folder, list_file, out_file = sys.argv[1], sys.argv[2], sys.argv[3]

# ---- ขั้นที่ 1: อ่าน label ทั้งหมด แล้วนับช่องว่างของแต่ละภาพ ----
# ภาพหนึ่งภาพระบุด้วย (เลขกล้อง, วันเวลา) เช่น (5, "2015-12-17_16.56")
free = {}                                    # (กล้อง, วันเวลา) -> จำนวนช่องว่าง
with open(os.path.join(data_folder, "CNRPark+EXT.csv"), newline="") as f:
    for row in csv.DictReader(f):            # 1 แถว = 1 ช่องจอด ใน 1 ภาพ
        if row["camera"] in ("A", "B"):      # กล้อง A, B เป็นชุด CNRPark เก่า ไม่ใช้ ข้ามไป
            continue
        key = (int(row["camera"]), row["datetime"])   # "05" -> 5
        if key not in free:
            free[key] = 0                    # ภาพที่ไม่มีช่องว่างเลย ก็ต้องได้ 0 ไม่ใช่หายไป
        if row["occupancy"] == "0":          # 0 = ว่าง, 1 = มีรถ
            free[key] += 1

# ---- ขั้นที่ 2: อ่านรายชื่อภาพ แปลงชื่อไฟล์ให้เป็น key แบบเดียวกัน แล้วเขียนคำตอบ ----
# บรรทัดในรายชื่อ: FULL_IMAGE_1000x750/SUNNY/2015-12-17/camera5/2015-12-17_1656.jpg
rows = []
with open(list_file) as f:
    for line in f:
        path = line.strip()
        if not path:                         # ข้ามบรรทัดว่าง
            continue
        cam_folder = path.split("/")[-2]     # "camera5"
        name = os.path.basename(path)[:-4]   # "2015-12-17_1656" (ตัด .jpg ออก)
        cam = int(cam_folder.replace("camera", ""))      # 5
        when = name[:-2] + "." + name[-2:]               # "2015-12-17_1656" -> "2015-12-17_16.56"
        if (cam, when) not in free:          # ภาพที่ไม่มี label ห้ามใช้วัดผล ให้หยุดเลยจะได้รู้ตัว
            sys.exit("no label for " + path)
        item = cam_folder + "_" + name       # ชื่อเดียวกับที่ run_baseline.py เขียน
        rows.append([item, free[(cam, when)]])

with open(out_file, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "true"])
    w.writerows(rows)

# ---- ขั้นที่ 3: พิมพ์ยอดรวม ไว้เทียบกับคู่มือ (tuning 305 ภาพ / 4,441 · test 152 ภาพ / 2,944) ----
print(len(rows), "pictures, total free", sum(r[1] for r in rows), "->", out_file)
