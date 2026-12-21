import sys, csv, os, cv2, numpy as np
from ultralytics import YOLO
data, rel, out = sys.argv[1:4]
cam_folder = rel.split("/")[-2]; cam = int(cam_folder[6:]); name = os.path.basename(rel)[:-4]
dt = name[:-2] + "." + name[-2:]
occ = {}
for r in csv.DictReader(open(os.path.join(data, "CNRPark+EXT.csv"))):
    if r["camera"].isdigit() and int(r["camera"]) == cam and r["datetime"] == dt:
        occ[int(r["slot_id"])] = int(r["occupancy"])
sx, sy = 1000/2592, 750/1944
slots = [(int(r["SlotId"]), float(r["X"])*sx, float(r["Y"])*sy, float(r["W"])*sx, float(r["H"])*sy) for r in csv.DictReader(open(os.path.join(data, f"camera{cam}.csv")))]
img = cv2.imread(os.path.join(data, rel))
b = YOLO("yolo11n.pt")(img, classes=[2,5,7], verbose=False)[0].boxes
xy = b.xyxy.cpu().numpy(); cf = b.conf.cpu().numpy()
cx, cy = (xy[:,0]+xy[:,2])/2, (xy[:,1]+xy[:,3])/2
wrong = []; nfree_true = nfree_pred = 0
for sid, x, y, w, h in slots:
    busy = bool(np.any((cx>=x)&(cx<=x+w)&(cy>=y)&(cy<=y+h)))
    t = occ.get(sid)
    nfree_true += (t == 0); nfree_pred += (not busy)
    ok = (t == 1) == busy
    col = (255,255,255) if ok else (200,0,200)
    cv2.rectangle(img, (int(x),int(y)), (int(x+w),int(y+h)), col, 1 if ok else 3)
    cv2.putText(img, str(sid), (int(x)+2,int(y)+12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    if not ok: wrong.append((sid, "label "+("free" if t==0 else "busy" if t==1 else "?"), "pred "+("busy" if busy else "free")))
for (x1,y1,x2,y2), c, a, bb in zip(xy, cf, cx, cy):
    cv2.rectangle(img, (int(x1),int(y1)), (int(x2),int(y2)), (255,180,0), 2); cv2.circle(img, (int(a),int(bb)), 4, (255,180,0), -1)
cv2.putText(img, f"{cam_folder} {name}  true free {nfree_true}  baseline free {nfree_pred}  cars found {len(xy)}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
cv2.putText(img, f"{cam_folder} {name}  true free {nfree_true}  baseline free {nfree_pred}  cars found {len(xy)}", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
cv2.imwrite(out, img)
print("slots", len(slots), "labelled", len(occ), "true free", nfree_true, "pred free", nfree_pred, "cars", len(xy), "conf min %.2f"%(cf.min() if len(cf) else 0))
print("wrong:", wrong)
