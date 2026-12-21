# cache_detections.py : รัน YOLO11n (ค่าเดียวกับ baseline) ครั้งเดียว แล้วเก็บกรอบรถไว้ ใช้ทดลองกฎได้เร็ว
# วิธีใช้: python cache_detections.py DATA_FOLDER LIST_FILE OUT.npz
import sys, os, numpy as np, cv2
from ultralytics import YOLO

root, list_file, out = sys.argv[1:4]
model = YOLO("yolo11n.pt")
res = {}
for p in [l.strip() for l in open(list_file) if l.strip()]:
    item = p.split("/")[-2] + "_" + os.path.basename(p)[:-4]
    b = model(cv2.imread(os.path.join(root, p)), classes=[2, 5, 7], verbose=False)[0].boxes
    res[item] = np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]]).astype(np.float32)
np.savez_compressed(out, **res)
print(len(res), "pictures ->", out)
