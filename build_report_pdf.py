"""Generate printable Thai PDF Final Report (`docs/Final_Report_Team6.pdf`) with embedded figures."""

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "docs" / "figures"
OUT_PDF = ROOT / "docs" / "Final_Report_Team6.pdf"

# Register Windows Tahoma (clean Thai + Latin glyphs)
pdfmetrics.registerFont(TTFont("ThaiReg", r"C:\Windows\Fonts\tahoma.ttf"))
pdfmetrics.registerFont(TTFont("ThaiBold", r"C:\Windows\Fonts\tahomabd.ttf"))
pdfmetrics.registerFontFamily("ThaiReg", normal="ThaiReg", bold="ThaiBold", italic="ThaiReg", boldItalic="ThaiBold")


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TTitle", parent=base["Title"], fontName="ThaiBold", fontSize=17, leading=23, textColor=colors.HexColor("#102A43"), spaceAfter=6),
        "subtitle": ParagraphStyle("TSub", parent=base["Normal"], fontName="ThaiReg", fontSize=10.5, leading=15, textColor=colors.HexColor("#334E68"), alignment=1, spaceAfter=12),
        "h1": ParagraphStyle("TH1", parent=base["Heading1"], fontName="ThaiBold", fontSize=13, leading=18, textColor=colors.HexColor("#102A43"), spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "h2": ParagraphStyle("TH2", parent=base["Heading2"], fontName="ThaiBold", fontSize=10.8, leading=15, textColor=colors.HexColor("#243B53"), spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("TBody", parent=base["Normal"], fontName="ThaiReg", fontSize=9.5, leading=14.5, spaceAfter=5),
        "bullet": ParagraphStyle("TBullet", parent=base["Normal"], fontName="ThaiReg", fontSize=9.3, leading=14, leftIndent=14, firstLineIndent=-8, spaceAfter=3),
        "caption": ParagraphStyle("TCap", parent=base["Normal"], fontName="ThaiReg", fontSize=8.4, leading=12, textColor=colors.HexColor("#486581"), alignment=1, spaceBefore=2, spaceAfter=8),
        "cell": ParagraphStyle("TCell", parent=base["Normal"], fontName="ThaiReg", fontSize=8.2, leading=11.5),
        "cellb": ParagraphStyle("TCellB", parent=base["Normal"], fontName="ThaiBold", fontSize=8.3, leading=11.5, textColor=colors.white),
    }


def styled_table(headers, rows, col_widths, st):
    data = [[Paragraph(h, st["cellb"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), st["cell"]) for c in row])
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4965")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD2D9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def img_flow(path: Path, width_cm: float):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    w_pt = width_cm * cm
    h_pt = w_pt * (h / w)
    return RLImage(str(path), width=w_pt, height=h_pt)


def build_pdf():
    st = make_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.7 * cm, bottomMargin=1.7 * cm,
        title="Team 6 Final Report - Parking Slot Counter (CNRPark+EXT)",
    )
    story = []

    # Header
    story.append(Paragraph("รายงานฉบับสมบูรณ์ (Final Report)", st["title"]))
    story.append(Paragraph(
        "ทีม 6 · ระบบนับช่องจอดรถว่างในลานจอดที่ไม่เคยเห็น (CNRPark+EXT)<br/>"
        "รายวิชา Computer Vision 312-3305 · วันที่ 27 ธันวาคม 2026<br/>"
        "สมาชิก: นาย อภิสักก์ คงภักดี (Kong19565) · นาย ธนัท จงธีรธนโชติ (winxtxrgit) · นาย สุรเชษฐ์ นรขุน (ten101popo)",
        st["subtitle"],
    ))

    # 1. Problem & Dataset
    story.append(Paragraph("1. ปัญหาและชุดข้อมูล (Problem & Dataset)", st["h1"]))
    story.append(Paragraph(
        "โปรเจกต์นี้พัฒนาระบบนับจำนวนช่องจอดรถว่าง (FREE slots) จากภาพกล้องวงจรปิดและพิกัดกรอบช่องจอด โดยมุ่งเน้นการนำไปใช้กับมุมกล้องใหม่ที่ไม่เคยเห็นตอนปรับค่า (unseen cameras) ให้มีความผิดพลาดลดลงอย่างน้อย 40% จาก Baseline ทางการ (Target <= 21.5%) และรันได้บนโน้ตบุ๊ก CPU เท่านั้น",
        st["body"],
    ))
    story.append(styled_table(
        ["ชุดข้อมูล", "กล้องที่ใช้", "จำนวนภาพ", "ช่องว่างจริง", "หน้าที่ในโปรเจกต์"],
        [
            ["Tuning Set (tuning_list.txt)", "camera2, 3, 4, 5, 8, 9", "305", "4,441", "ดูภาพผิด ปรับค่า และฝึก Classical Classifier"],
            ["Hard Set (hard_list.txt)", "camera2, 3, 4, 5, 8, 9", "150", "906", "ภาพที่ Baseline ผิด ใช้ตรวจว่าแก้เคสยากได้จริง"],
            ["Test Set (test_list.txt)", "camera1, 6, 7", "152", "2,944", "วัดคะแนนเท่านั้น (ห้ามใช้เลือกพารามิเตอร์)"],
            ["Hidden Test Set (Demo Day)", "ภาพอื่นของ camera1, 6, 7", "อาจารย์เลือก", "ซ่อน", "รันสดวัน Demo Day โดยไม่มีไฟล์ label"],
        ],
        [4.0 * cm, 3.2 * cm, 2.3 * cm, 2.1 * cm, 5.8 * cm], st,
    ))
    story.append(Spacer(1, 5))
    story.append(img_flow(FIG_DIR / "cameras_picture.jpg", 13.5))
    story.append(Paragraph(
        "รูปที่ 1: มุมกล้องทั้ง 9 ตัวของ CNRPark+EXT (ODbL v1.0, Amato et al., 2017) — กรอบแดงคือกล้องทดสอบ (1, 6, 7)",
        st["caption"],
    ))

    # 2. Ground Truth
    story.append(Paragraph("2. Ground Truth (make_gt.py) และการตรวจสอบ", st["h1"]))
    story.append(Paragraph(
        "ทีมพัฒนา make_gt.py เพื่อสร้างเฉลยจำนวนช่องว่างจริงจาก CNRPark+EXT.csv โดยข้ามกล้องชุดเก่า (A, B) จับคู่ชื่อโฟลเดอร์ camera5 กับรหัส '05' และชื่อไฟล์ 2015-12-17_1656.jpg กับเวลา '2015-12-17_16.56' แล้วนับแถวที่ occupancy == 0 ผลลัพธ์ตรงตามคู่มือ 100%: gt_tuning.csv = 305 ภาพ (4,441 ช่องว่าง) และ gt_test.csv = 152 ภาพ (2,944 ช่องว่าง) พร้อมตรวจสุ่มภาพจริงคู่กับพิกัดกรอบที่ย่อด้วยสัดส่วน 1000/2592",
        st["body"],
    ))

    # 3. Baseline
    story.append(Paragraph("3. ระบบตั้งต้น (Official Baseline — run_baseline.py)", st["h1"]))
    story.append(Paragraph(
        "Baseline ทางการใช้ YOLO11n (yolo11n.pt, imgsz=640, conf=0.25, คลาส car/bus/truck) ร่วมกับกฎจุดกลางกรอบรถตกในช่องจอด วัดคะแนนด้วย score.py (สูตร error % = sum|pred - true| / sum(true) x 100) ได้ผลตรงกับคู่มืออาจารย์ทุกทศนิยม: Tuning Set = 17.2% (12.3 FPS), Hard Set = 82.1%, และ Test Set = 35.9% (camera1: 61.6%, camera6: 32.1%, camera7: 23.7%, 10.6 FPS) เป้าหมายคือ Target <= 21.5%",
        st["body"],
    ))

    # 4. Failure Types
    story.append(Paragraph("4. การวิเคราะห์ความผิดพลาด (Failure Types บนกล้องปรับค่า)", st["h1"]))
    story.append(Paragraph(
        "จากการตรวจสอบ 305 ภาพ (9,882 ช่อง) ใน Tuning Set ด้วย analyze_failures.py พบช่องผิดทั้งหมด 780 ช่อง โดย 98.5% เป็นการพลาดรถที่จอดอยู่ (False Free / FN = 768) และทายเกินจริงเพียง 12 ช่อง (FP = 1.5%) แบ่งเป็นประเภทหลักได้ดังนี้:",
        st["body"],
    ))
    story.append(styled_table(
        ["อันดับ", "ประเภทความผิดพลาด (Failure Type)", "จำนวนช่อง", "สัดส่วน", "สาเหตุหลักที่พบจากการดูภาพจริง"],
        [
            ["1", "รถอยู่ไกล / ขนาดเล็กในแถวหลัง", "632", "81.0%", "ย่อภาพ 1000x750 เหลือ 640px ทำให้รถแถวหลังเหลือ ~25px จน YOLO11n มองไม่เห็น"],
            ["2", "เงาเข้ม / กิ่งไม้บัง / แสงจ้า / ฝน", "95", "12.2%", "กิ่งไม้บังตัวรถหรือแสงสะท้อนกระจกจัดจน confidence ตกต่ำกว่า 0.25"],
            ["3", "จุดกลางเยื้องนอกช่อง + รถข้างเคียงล้ำช่อง", "47", "6.0%", "มุมกล้องเฉียง/ขอบภาพทำให้จุดกลางกรอบรถตกนอกช่อง (38) หรือล้ำเข้าช่องว่าง (9)"],
            ["4", "อื่นๆ (รถสีมืดมาก / วัตถุอื่น)", "6", "0.8%", "รถสีดำคอนทราสต์ต่ำมากหรือวัตถุริมทาง"],
        ],
        [1.2 * cm, 4.3 * cm, 2.2 * cm, 1.6 * cm, 8.1 * cm], st,
    ))
    story.append(Spacer(1, 6))
    fg_table = Table([
        [img_flow(FIG_DIR / "failure_gallery/failure_2_distant_small_car.jpg", 8.2),
         img_flow(FIG_DIR / "failure_gallery/failure_3_shadow_tree_weather.jpg", 8.2)],
        [Paragraph("Failure #1: รถไกลแถวหลัง (camera8 พลาด 22 คัน)", st["caption"]),
         Paragraph("Failure #2: กิ่งไม้บังตัวรถ (camera4 ช่อง 193)", st["caption"])],
        [img_flow(FIG_DIR / "failure_gallery/failure_1_centre_shift_oblique.jpg", 8.2),
         img_flow(FIG_DIR / "failure_gallery/failure_5_neighbor_car_spillover.jpg", 8.2)],
        [Paragraph("Failure #3: จุดกลางกรอบรถเยื้องนอกช่อง (camera8 ช่อง 513-514)", st["caption"]),
         Paragraph("Failure #3b: รถข้างเคียงล้ำช่องว่าง (camera8 ช่อง 280:FP)", st["caption"])],
    ], colWidths=[8.6 * cm, 8.6 * cm])
    fg_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(fg_table)

    story.append(PageBreak())

    # 5. Improvements
    story.append(Paragraph("5. วิธีปรับปรุงที่พัฒนาและการวัดผลทีละขั้น (คงโมเดล yolo11n.pt เดิม)", st["h1"]))
    story.append(Paragraph(
        "• <b>Improvement 1 — YOLO11n Settings (imgsz=1024, conf=0.04, iou=0.60, classes=[2,3,5,7]):</b> แก้ Failure #1 โดยคงความละเอียดใกล้เคียงภาพต้นฉบับ 1000px (ตัด imgsz=1280 ทิ้งเพราะแม่นขึ้นแค่ 0.1% แต่ช้าลงเหลือ 5.8 FPS) ลด Tuning Error 17.2% -> 2.5% และ Test Error 35.9% -> 9.0%",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Improvement 2 — Geometry Matching (Lower-80% Overlap >= 0.28 + 1-to-1 Hungarian):</b> แก้ Failure #3 โดยใช้ส่วนล่าง 80% ของกรอบรถแทนฐานล้อบนพื้นจอดร่วมกับคะแนนค่าเฉลี่ยเรขาคณิตและจับคู่ 1-ต่อ-1 (ดีกว่า Naive Overlap 1.87% -> 1.80%) ลด Test camera1 จาก 20.9% เหลือ 5.1% และ Test ALL จาก 9.0% -> 4.4%",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Improvement 3 — Classical CV (CIE-LAB CLAHE, clipLimit=2.0, grid=8x8):</b> แก้ Failure #2 โดยปรับคอนทราสต์เฉพาะช่องความสว่าง L ไม่ให้สีเพี้ยน ลด Tuning Error 1.8% -> 1.7% และ Test ALL 4.4% -> 4.0%",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Improvement 4 — Classical CV Texture Low-Conf Filter (Sobel+Canny+LBP+LAB):</b> ฝึกเฉพาะกล้องปรับค่า 2,3,4,5,8,9 เพื่อตรวจสอบเฉพาะกรอบความมั่นใจต่ำ (0.04 <= conf < 0.12 เฉลี่ย 0-3 ช่อง/ภาพ) ปฏิเสธเมื่อ Texture ชี้ว่าว่าง (p < 0.05) ได้ Tuning Error ต่ำสุด 1.6% และ Test ALL 4.2% (6.1 FPS) ส่วนการทดลอง Classical Rescue ถูกตัดทิ้ง (Drop) เพราะเงากิ่งไม้บนพื้นว่างทำให้เกิด False Busy สูง (1.8% -> 10.0%)",
        st["bullet"],
    ))
    story.append(Spacer(1, 5))
    story.append(styled_table(
        ["ระบบ / ขั้นตอน", "Tuning", "Hard Set", "cam1", "cam6", "cam7", "Test ALL", "ลด Error", "CPU FPS"],
        [
            ["Official Baseline (640+Centre)", "17.2%", "82.1%", "61.6%", "32.1%", "23.7%", "35.9%", "—", "10.6"],
            ["+Imp 1 (1024, conf=0.04)", "2.5%", "8.7%", "20.9%", "8.3%", "2.4%", "9.0%", "-74.9%", "7.8"],
            ["+Imp 2 (Overlap 1-to-1)", "1.8%", "6.2%", "5.1%", "6.3%", "2.5%", "4.4%", "-87.7%", "7.7"],
            ["+Imp 3 (Classical LAB-CLAHE)", "1.7%", "6.1%", "5.6%", "5.5%", "1.9%", "4.0%", "-88.9%", "6.3"],
            ["+Imp 4 Final (+Classical Filter)", "1.6%", "6.1%", "5.4%", "5.8%", "2.1%", "4.2%", "-88.3%", "6.1"],
        ],
        [4.8 * cm, 1.45 * cm, 1.65 * cm, 1.35 * cm, 1.35 * cm, 1.35 * cm, 1.75 * cm, 1.75 * cm, 1.65 * cm], st,
    ))
    story.append(Spacer(1, 6))
    story.append(img_flow(FIG_DIR / "ablation_comparison.png", 15.0))
    story.append(Paragraph("รูปที่ 2: การเปรียบเทียบ Error (%) และความเร็ว CPU (FPS) ในแต่ละขั้นตอนการปรับปรุง", st["caption"]))

    story.append(PageBreak())

    story.append(Paragraph("ภาพเปรียบเทียบ Before (Official Baseline) vs After (Final System) บนกล้องทดสอบ", st["h2"]))
    story.append(img_flow(FIG_DIR / "before_after_camera1.jpg", 16.5))
    story.append(Paragraph("รูปที่ 3: camera1_2015-11-12_1139 — ว่างจริง 1 ช่อง | Baseline ทาย 21 ช่อง (ผิด 20) -> Final ทาย 1 ช่อง (ผิด 0)", st["caption"]))
    story.append(img_flow(FIG_DIR / "before_after_camera6.jpg", 16.5))
    story.append(Paragraph("รูปที่ 4: camera6_2015-12-18_1422 (ภาพตัวอย่างคู่มือหน้า 9) — ว่างจริง 4 ช่อง | Baseline ทาย 10 (ผิด 6) -> Final ทาย 4 (ผิด 0)", st["caption"]))

    # 6. Classical vs Model
    story.append(Paragraph("6. เปรียบเทียบวิธี Classical CV กับโมเดล Pretrained", st["h1"]))
    story.append(styled_table(
        ["วิธีการ", "ประเภท", "Tuning Error", "Test Error (152 ภาพ)", "CPU FPS"],
        [
            ["Classical Rule-Based (Canny+Sobel, ไม่เทรน)", "Classical CV ล้วน", "23.4%", "23.8%", "21.7 FPS"],
            ["Classical Features + LogReg (23 features, Tuning only)", "Classical CV + Linear", "8.8% (9.7% LOCO)", "11.5%", "24.1 FPS"],
            ["Official Baseline (Pretrained YOLO11n 640+Centre)", "Pretrained DL", "17.2%", "35.9%", "10.6 FPS"],
            ["Final Hybrid System (CLAHE+YOLO11n@1024+Overlap+Classical)", "Classical + Pretrained DL", "1.6%", "4.2%", "6.1 FPS"],
        ],
        [6.8 * cm, 3.3 * cm, 2.5 * cm, 2.7 * cm, 2.1 * cm], st,
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "วิธี Classical CV ล้วน (Sobel+Canny+Laplacian+LAB+Uniform LBP ที่ปรับขนาดช่องจอดเป็น 32x32) ทำงานได้เร็วกว่า Baseline ถึง 2.3 เท่า (24.1 FPS) และลด Error บนกล้องที่ไม่เคยเห็นได้ถึง 11.5% เพราะไม่สูญเสียรายละเอียดของรถแถวไกลจากการย่อภาพเต็ม อย่างไรก็ตามยังมีข้อจำกัดเมื่อเจอเงาต้นไม้เข้มบนพื้นว่าง เมื่อผสานจุดเด่นของ Classical CV เข้ากับ YOLO11n@1024 และ 1-to-1 Overlap จึงได้ความแม่นยำสูงสุด (Error 4.2%) ที่ 6.1 FPS บน CPU",
        st["body"],
    ))

    # 7. Deployment Design & Hidden Test
    story.append(Paragraph("7. การออกแบบการใช้งานจริง (Deployment Design), ชุดทดสอบซ่อน และข้อจำกัด", st["h1"]))
    story.append(Paragraph(
        "• <b>สถานที่และตำแหน่งติดตั้ง:</b> ลานจอดรถกลางแจ้งหน้าอาคารเรียน ติดตั้งกล้อง IP Camera สูง 8-10 เมตร มุมก้ม 30-40 องศา หันทิศเหนือ-ใต้เลี่ยงแสงย้อนเลนส์ ให้ความกว้างช่องจอดแถวไกลสุด >= 40 พิกเซล<br/>"
        "• <b>แสง ความละเอียด และ FPS:</b> ใช้ภาพ 1280x720 หรือ 1000x750 พร้อมไฟ LED ลานจอด >= 50 Lux ในเวลากลางคืน รันบน Edge Mini-PC (CPU Intel i5 ไม่มี GPU) ที่ความถี่ 0.5-1 FPS (ระบบรองรับได้ 6.1 FPS จึงแชร์ได้หลายกล้อง) ส่งยอดว่างขึ้นป้าย LED<br/>"
        "• <b>จุดที่รู้ว่าจะพัง:</b> (1) กล้องขยับจากลมแรงทำให้พิกัดช่องจอดคลาดเคลื่อน (2) ต้นไม้โตบังตัวรถ >70% (3) กลางคืนไม่มีไฟหรือหมอก/ฝนหนักเกาะเลนส์ (4) รถจอดคร่อมสองช่อง (แก้ได้ด้วย Temporal Smoothing โหวตย้อนหลัง 5 เฟรมในระบบจริง)<br/>"
        "• <b>ชุดทดสอบซ่อน (Demo Day) และสิ่งที่ยังทำไม่ได้:</b> ระบบ run_system.py และ app.py ใช้โมดูล src/parking_system.py ชุดเดียวกันและไม่อ่านไฟล์ label ใดๆ ตอนรัน (รอเติมคะแนนจริงจากชุดทดสอบซ่อนวัน Demo Day) ข้อผิดพลาดที่เหลือ 4.2% มาจากรถที่โดนกิ่งไม้บังเกือบมิด รถที่ถูกตัดขอบเฟรมล่าง และป้ายกำกับต้นฉบับบางช่องที่คลุมเครือ",
        st["body"],
    ))

    # 8. Team & AI Use Note
    story.append(Paragraph("8. การแบ่งงานสมาชิกทีม และ AI Use Note", st["h1"]))
    story.append(Paragraph(
        "• <b>นาย อภิสักก์ คงภักดี (Kong19565):</b> make_gt.py, Official Baseline, Hard Set + Failure Analysis, Improvement 1 (YOLO11n Settings)<br/>"
        "• <b>นาย ธนัท จงธีรธนโชติ (winxtxrgit):</b> สถาปัตยกรรมกลาง src/parking_system.py, Improvement 2 (Overlap + Hungarian 1-to-1), Gradio Web App (app.py)<br/>"
        "• <b>นาย สุรเชษฐ์ นรขุน (ten101popo):</b> Improvement 3 & 4 (Classical LAB-CLAHE + Texture Verifier), Classical vs Model Comparison, experiment_log.csv, Unit Tests และรายงานฉบับสมบูรณ์<br/>"
        "• <b>AI Use Note:</b> ทีมใช้ AI ช่วยร่างโครงสร้างโค้ด Python สคริปต์รันการทดลอง และจัดรูปแบบรายงาน โดยสมาชิกทีมเป็นผู้ตรวจสอบความถูกต้องตามคู่มือฉบับ 21 ธ.ค. 2026 ปรับเปลี่ยนจากโค้ดเก่า (PKLot/YOLO26n) มาใช้ CNRPark+EXT/YOLO11n ตรวจยืนยันตัวเลข Ground Truth ด้วยตา คุมกติกาไม่ให้ข้อมูลกล้องทดสอบรั่วไหล ตัดสินใจคัดเลือก/ตัดทิ้งการทดลองเอง และรันทดสอบซ้ำทั้งหมดบนเครื่อง CPU",
        st["body"],
    ))

    doc.build(story)
    print(f"Generated PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
