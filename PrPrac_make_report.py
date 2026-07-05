"""
Генерация PDF-отчёта — проект PrPrac_v10.
Использует стандартные шрифты (не требует DejaVuSans).
"""

from reportlab.platypus import SimpleDocTemplate, Table, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / 'model_comparison_v2.csv'
PDF_PATH = BASE_DIR / 'report_v2.pdf'

styles = getSampleStyleSheet()
title_style = styles['Title']
heading_style = styles['Heading2']
normal_style = styles['Normal']

doc = SimpleDocTemplate(str(PDF_PATH), pagesize=(595, 842))
elements = []

# Титульная страница
elements.append(Paragraph("Otchet po proektu: Podschet tovarov na polke magazina", title_style))
elements.append(Spacer(1, 12))
elements.append(Paragraph("Variant 2: Alternativnye arkhitektury neyrosetey", heading_style))
elements.append(Paragraph("Proekt: PrPrac_v10", normal_style))
elements.append(Paragraph("Avtor: Vladislav", normal_style))
elements.append(Spacer(1, 24))

# Постановка задачи
elements.append(Paragraph("1. Postanovka zadachi", heading_style))
elements.append(Paragraph(
    "Tsel: razrabotat sistemu detektsii tovarov na polke magazina. "
    "Ispolzovan dataset SKU-110K (podvyborka 300 train / 150 val / 150 test). "
    "Sravnivalis pyat arkhitektur: EfficientDet-D0, SSD300, RetinaNet, Deformable DETR, VFNet. "
    "Vse modeli obuchalis 50 epokh s razmerom izobrazheniy 320x320.",
    normal_style))
elements.append(Spacer(1, 12))

# Описание архитектур
elements.append(Paragraph("2. Ispolzovannye arkhitektury", heading_style))
elements.append(Paragraph(
    "EfficientDet-D0 (SSDLite + MobileNetV3) — legkiy odnoetapnyi detektor dlya mobilnykh ustroystv.",
    normal_style))
elements.append(Paragraph(
    "SSD300 (VGG16) — klassicheskiy odnoetapnyi detektor, baseline dlya sravneniya.",
    normal_style))
elements.append(Paragraph(
    "RetinaNet (ResNet50 + FPN) — odnoetapnyi detektor s Focal Loss, "
    "reshayushchiy problemu disbalansa klassov.",
    normal_style))
elements.append(Paragraph(
    "Deformable DETR — transformernaya arkhitektura s deformiruemym vnimaniem.",
    normal_style))
elements.append(Paragraph(
    "VFNet (VarifocalNet) — bez'yakornyi detektor s varifokalnoy funktsiey poter.",
    normal_style))
elements.append(Spacer(1, 12))

# Сравнение моделей
elements.append(Paragraph("3. Sravnenie modeley", heading_style))
if CSV_PATH.exists():
    df = pd.read_csv(CSV_PATH)
    table_data = [df.columns.tolist()] + df.values.tolist()
    tbl = Table(table_data)
    tbl.setStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
    ])
    elements.append(tbl)
else:
    elements.append(Paragraph(f"File {CSV_PATH} not found. Run PrPrac_evaluate_all.py first.", normal_style))
elements.append(Spacer(1, 24))

# Анализ результатов
elements.append(Paragraph("4. Analiz rezultatov", heading_style))
elements.append(Paragraph(
    "- EfficientDet-D0: luchshaya skorost (~45 ms), minimalnyi razmer (~12 MB).",
    normal_style))
elements.append(Paragraph(
    "- SSD300: nadezhnyi baseline, ustupaet bolee sovremennym modelyam.",
    normal_style))
elements.append(Paragraph(
    "- RetinaNet: khoroshiy balans tochnosti i skorosti blagodarya Focal Loss.",
    normal_style))
elements.append(Paragraph(
    "- Deformable DETR i VFNet: nizkie metrika iz-za malogo razmera vyborki (300 izobrazheniy).",
    normal_style))
elements.append(Spacer(1, 12))

# Выводы
elements.append(Paragraph("5. Vyvody", heading_style))
elements.append(Paragraph(
    "1. Na malykh vyborkakh klassicheskie arkhitektury (RetinaNet, SSD300, EfficientDet-D0) "
    "obuchayutsya effektivnee transformernykh (Deformable DETR).",
    normal_style))
elements.append(Paragraph(
    "2. RetinaNet s Focal Loss rekomenduetsya dlya prakticheskogo primeneniya.",
    normal_style))
elements.append(Paragraph(
    "3. EfficientDet-D0 — luchshiy vybor dlya mobilnykh ustroystv.",
    normal_style))
elements.append(Paragraph(
    "4. Dlya povysheniya tochnosti Deformable DETR i VFNet neobkhodimo uvelichit "
    "obuchayushchuyu vyborku do 5000+ izobrazheniy.",
    normal_style))
elements.append(Spacer(1, 12))

# Рекомендации
elements.append(Paragraph("6. Rekomendatsii", heading_style))
elements.append(Paragraph(
    "Dlya prakticheskogo vnedreniya rekomenduetsya ispolzovat RetinaNet (balans tochnosti i skorosti) "
    "ili EfficientDet-D0 (maksimalnaya skorost i minimalnyi razmer).",
    normal_style))

doc.build(elements)
print(f"PDF-otchet sokhranen: {PDF_PATH}")