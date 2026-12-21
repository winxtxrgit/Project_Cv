# show_gt.py : เปิดภาพ 1 ภาพ แล้ววาดกรอบช่องจอดตาม label  เขียว = ว่าง, แดง = มีรถ
# ใช้ตอนอาจารย์สุ่มแถวใน gt.csv แล้วถามว่าช่องไหนว่าง
#
# วิธีใช้:  python show_gt.py DATA_FOLDER ITEM [OUT.png]
# ตัวอย่าง: python show_gt.py ..\Project_Cv\data\CNRPark-EXT camera5_2015-12-17_1656
# (ITEM คือค่าในคอลัมน์ item ของ gt.csv)

import sys
import os
import csv
import glob
import cv2

data_folder, item = sys.argv[1], sys.argv[2]
out_file = sys.argv[3] if len(sys.argv) > 3 else item + "_gt.png"

cam_folder, name = item.split("_", 1)                 # "camera5", "2015-12-17_1656"
cam = int(cam_folder.replace("camera", ""))
when = name[:-2] + "." + name[-2:]                    # "2015-12-17_16.56"
day = name[:10]                                       # "2015-12-17"

# หาไฟล์ภาพ (ไม่รู้ว่าอยู่โฟลเดอร์ SUNNY / OVERCAST / RAINY เลยค้นทั้งสาม)
found = glob.glob(os.path.join(data_folder, "FULL_IMAGE_1000x750", "*", day, cam_folder, name + ".jpg"))
img = cv2.imread(found[0])

# label ของภาพนี้: slot_id -> occupancy
occ = {}
with open(os.path.join(data_folder, "CNRPark+EXT.csv"), newline="") as f:
    for row in csv.DictReader(f):
        if row["camera"] not in ("A", "B") and int(row["camera"]) == cam and row["datetime"] == when:
            occ[int(row["slot_id"])] = int(row["occupancy"])

# กรอบช่องจอดจาก cameraN.csv (พิกัดของภาพ 2592x1944 ต้องย่อเป็น 1000x750)
sx, sy = 1000 / 2592, 750 / 1944
free_ids = []
with open(os.path.join(data_folder, "camera%d.csv" % cam), newline="") as f:
    for r in csv.DictReader(f):
        sid = int(r["SlotId"])
        if sid not in occ:                            # ช่องที่ไม่มี label ในภาพนี้ ไม่นับ ไม่วาด
            continue
        x, y = int(float(r["X"]) * sx), int(float(r["Y"]) * sy)
        w, h = int(float(r["W"]) * sx), int(float(r["H"]) * sy)
        color = (0, 200, 0) if occ[sid] == 0 else (0, 0, 255)      # BGR: เขียว = ว่าง, แดง = มีรถ
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3 if occ[sid] == 0 else 1)
        cv2.putText(img, str(sid), (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        if occ[sid] == 0:
            free_ids.append(sid)

title = "%s  free %d / %d slots (green = free)" % (item, len(free_ids), len(occ))
cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
cv2.imwrite(out_file, img)
print(title)
print("free slot ids:", sorted(free_ids))
print("saved", out_file)
