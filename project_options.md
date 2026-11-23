# Computer Vision 312-3305 · ตัวเลือกโปรเจกต์ทั้ง 10 หัวข้อ

ที่มา: สไลด์ Lecture 3 "The 10 project options" (`IMG_5628.heic`, `project_options_slide.jpg`)

## ตารางจากสไลด์

| # | Project | ชื่อภาษาไทย | Fixed baseline (ready-made) | The real challenge |
|---|---|---|---|---|
| 1 | People in/out counter | ระบบนับคนเข้า/ออก | Ultralytics ObjectCounter | Hidden people, ID switches |
| 2 | Vehicle counter + Thai vehicles | ระบบนับยานพาหนะ รวมรถแบบไทย | Ultralytics ObjectCounter (COCO) | Tuk-tuks, songthaews, bikes |
| 3 | Fall detection | ระบบตรวจจับการหกล้ม | MediaPipe pose + angle rule | Lying, bending look like falls |
| 4 | Rep counter, 3 exercises | ระบบนับจำนวนครั้งการออกกำลังกาย 3 ท่า | Ultralytics Workouts Monitoring | Views, speeds, half reps |
| 5 | Zone occupancy + time in zone | ระบบนับคนในพื้นที่และจับเวลาที่อยู่ในพื้นที่ | Ultralytics region counter | ID switches break the time |
| 6 | Parking at a new place | ระบบตรวจช่องจอดรถในลานจอดใหม่ | Ultralytics ParkingManagement | Unseen lot, shadows, night |
| 7 | Rice grain counter + grader | ระบบนับเมล็ดข้าวและคัดเกรด | Otsu threshold + contours | Touching and broken grains |
| 8 | PPE compliance checker | ระบบตรวจการสวมอุปกรณ์ป้องกันส่วนบุคคล (PPE) | Published SH17 YOLOv8n | Small items, the right person |
| 9 | Document scanner + Thai OCR | ระบบสแกนเอกสารและอ่านข้อความภาษาไทย (OCR) | Contour + homography + EasyOCR | Glare, angles, Thai marks |
| 10 | Gesture control incl. swipes | ระบบควบคุมด้วยท่าทางมือ รวมการปัด | MediaPipe Gesture Recognizer | False triggers, distance |

## เกณฑ์ที่ใช้ประเมินความยาก

โปรเจกต์น่าจะมีรูปแบบเดียวกับ Lab 2 คือ รัน baseline สำเร็จรูป → หาเคสที่พัง (M2) → แก้แล้วพิสูจน์ด้วยตัวเลขก่อน/หลัง (M3) ใน Lab 2 เป้าคือลด error 40% แต่เกณฑ์ของโปรเจกต์ต้องดูจากประกาศของอาจารย์อีกที ผมจึงให้คะแนนแต่ละหัวข้อตาม 5 เรื่องนี้:

1. **เก็บข้อมูล:** ถ่ายเองได้ง่ายแค่ไหน ต้องไปสถานที่พิเศษ ต้องถ่ายตอนกลางคืน หรือต้องถ่ายคนอื่นหรือไม่
2. **ทำเฉลย (ground truth):** นับหรือติดป้ายคำตอบที่ถูกได้ง่ายแค่ไหน
3. **วัดผล:** มีตัวเลขชัด ๆ ไว้เทียบก่อน/หลังหรือไม่
4. **ทางแก้:** มีวิธีแก้ที่เห็นผลชัดและทำได้ในเวลาเรียนหรือไม่ หรือต้องเทรนโมเดลใหม่
5. **เครื่อง:** รันบน MacBook M2 RAM 16 GB ไม่มี GPU NVIDIA ได้สบายหรือไม่

## ประเมินทีละหัวข้อ

| # | หัวข้อ | ความยาก | เหตุผลสั้น ๆ |
|---|---|---|---|
| 7 | Rice grain counter + grader | ⭐⭐ ง่าย–กลาง | ซื้อข้าวมาถ่ายบนกระดาษสีเข้มได้เลย ควบคุมแสงได้ ไม่ต้องถ่ายคน นับเฉลยได้ (วางข้าวทีละ 100 เม็ด) ทางแก้เป็น CV คลาสสิกที่เรียนอยู่ (morphology, distance transform, watershed, วัดความยาวเม็ดแยกเม็ดหัก) รันบน CPU เร็วมาก |
| 4 | Rep counter, 3 exercises | ⭐⭐ ง่าย–กลาง | ถ่ายตัวเองออกกำลังกาย นับครั้งที่ถูกได้ง่าย ทางแก้คือปรับ threshold ของมุมข้อต่อ ใส่ hysteresis, smoothing และเลือกข้อต่อตามท่า YOLO-pose ขนาด n รันบน M2 ได้ ข้อเสียคือต้องถ่ายหลายมุม หลายความเร็ว และต้องตั้งใจทำ half rep |
| 3 | Fall detection | ⭐⭐–⭐⭐⭐ กลาง | ถ่ายกันเองได้ (ล้มลงบนที่นอน) เป็นงานจำแนก ล้ม/ไม่ล้ม วัดได้ชัด ทางแก้มีเยอะ เช่น ดูความเร็วสะโพกที่ตกลง ดูช่วงเวลา หรือเทรน kNN บน keypoints แบบ Lab 2 แต่ต้องถ่ายเยอะพอทั้งท่าล้มและท่านอน/ก้ม และต้องระวังเจ็บ |
| 10 | Gesture control incl. swipes | ⭐⭐⭐ กลาง | Gesture Recognizer ไม่มี swipe ให้ ต้องเขียนเองจาก trajectory ของมือ วัด false trigger และความไกลได้ ถ่ายเองได้ แต่การวัด "false trigger ต่อนาที" ต้องออกแบบการทดสอบให้ดี |
| 1 | People in/out counter | ⭐⭐⭐ กลาง | ระบบพร้อมใช้ วัดผลง่าย (นับคนเข้า/ออก) แต่ต้องถ่ายประตูที่มีคนเดินซ้อนกัน ต้องขอความยินยอมคนในวิดีโอ ปัญหาบังกัน/ID สลับแก้ให้หายยาก ทางแก้ส่วนใหญ่คือจูน tracker และตำแหน่งเส้น |
| 9 | Document scanner + Thai OCR | ⭐⭐⭐ กลาง | ถ่ายเอกสารเองได้ง่าย ส่วน homography ไม่ยาก แต่ต้องพิมพ์ข้อความเฉลยเพื่อวัด CER และการทำให้ OCR ภาษาไทย (วรรณยุกต์ สระบน/ล่าง) ดีขึ้น 40% ยาก ทางแก้หลักคือ preprocessing หรือเปลี่ยน engine OCR |
| 5 | Zone occupancy + time in zone | ⭐⭐⭐–⭐⭐⭐⭐ กลาง–ยาก | ต้องทำเฉลยเวลาเข้า/ออกโซนของแต่ละคน ซึ่งเสียเวลามาก ปัญหา ID สลับเป็นเรื่องเดียวกับหัวข้อ 1 แต่ทำให้เวลาเพี้ยนหนักกว่า |
| 2 | Vehicle counter + Thai vehicles | ⭐⭐⭐⭐ ยาก | COCO ไม่มีคลาสตุ๊กตุ๊ก/สองแถว ต้องติดกรอบภาพเองหลายร้อยภาพแล้ว fine-tune YOLO การเทรนบน M2 ทำได้แต่ช้า (หรือใช้ Colab GPU) ข้อดีคือเห็นผลก่อน/หลังชัดมาก |
| 6 | Parking at a new place | ⭐⭐⭐⭐ ยาก | ต้องหาจุดถ่ายลานจอดจากที่สูง ถ่ายหลายช่วงเวลารวมกลางคืน ต้องวาดช่องจอดเอง เงาและกลางคืนแก้ยาก |
| 8 | PPE compliance checker | ⭐⭐⭐⭐⭐ ยากสุด | ต้องมีภาพไซต์ก่อสร้างหรือจัดฉากใส่หมวก/เสื้อกั๊กเอง ของชิ้นเล็กตรวจยาก และต้องจับคู่อุปกรณ์กับ "คนที่ถูกคน" ส่วนใหญ่ต้อง fine-tune |

## สรุป: หัวข้อที่น่าจะทำได้ดีที่สุด

1. **#7 Rice grain counter + grader (แนะนำที่สุด)**
   - ควบคุมข้อมูลได้ 100% ถ่ายใหม่ได้ทุกเมื่อ ไม่ติดเรื่องความเป็นส่วนตัว
   - baseline (Otsu + contours) พังตรงเม็ดข้าวที่ติดกันแบบเห็นชัด จึงหาเคสพังได้ง่าย
   - watershed + distance transform มักลด error การนับได้มาก จึงมีโอกาสถึงเป้าก่อน/หลังสูง
   - ตรงกับเนื้อหาวิชา (threshold, contour, morphology, shape descriptor)
   - ความเสี่ยง: ส่วน "grader" ต้องตั้งเกณฑ์เม็ดหักให้ชัด เช่น ความยาวน้อยกว่าสัดส่วนหนึ่งของเม็ดเต็ม
2. **#4 Rep counter:** นับเฉลยง่าย วัดผลชัด แก้ด้วยตรรกะ ไม่ต้องเทรนโมเดล
3. **#3 Fall detection:** วัดผลชัด และใช้ความรู้จาก Lab 2 (kNN บน feature) ได้ตรง ๆ

หัวข้อที่ไม่แนะนำถ้าอยากได้ผลดีแบบเสี่ยงน้อย: #8, #6 และ #2 เพราะต้องติดป้ายข้อมูลเยอะหรือหาข้อมูลยาก

## สิ่งที่ยังต้องเช็กกับอาจารย์ก่อนเลือก

- จำนวนคนต่อทีม และกำหนดส่ง M1–M3
- เกณฑ์ผ่านของโปรเจกต์ (ใช้ลด error 40% แบบ Lab 2 หรือไม่)
- แต่ละหัวข้อจำกัดจำนวนทีมที่เลือกได้หรือไม่
- ต้องใช้ข้อมูลที่เก็บเองหรือใช้ dataset สาธารณะได้
