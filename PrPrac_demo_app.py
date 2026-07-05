"""
Демонстрационное веб-приложение на Gradio — проект PrPrac_v10.
Использует модель SSD300 для детекции товаров на полках.
"""

import gradio as gr
import cv2
import numpy as np
import json
import torch
import torchvision
from PIL import Image
from torchvision.transforms import ToTensor
import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'ssd300_sku_v2.pth'
HISTORY_PATH = BASE_DIR / 'history_v2.json'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")
print(f"Загрузка модели из {MODEL_PATH}...")

# Загрузка SSD300
model = torchvision.models.detection.ssd300_vgg16(weights=None, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()
print("Модель SSD300 готова.")


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


def process_image(image, conf=0.3, gt_file=None):
    if isinstance(image, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        img = image

    orig_size = img.size
    img_resized = img.resize((320, 320), Image.Resampling.LANCZOS)
    transform = ToTensor()
    img_tensor = transform(img_resized).unsqueeze(0).to(device)

    with torch.no_grad():
        predictions = model(img_tensor)

    scale_x = orig_size[0] / 320
    scale_y = orig_size[1] / 320

    boxes = predictions[0]['boxes'].cpu().numpy()
    scores = predictions[0]['scores'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()

    keep = (scores >= conf) & (labels == 1)
    boxes = boxes[keep]
    scores = scores[keep]

    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    count = len(boxes)
    img_draw = image.copy()

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_draw, f'{score:.2f}', (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    text = f'Обнаружено товаров: {count}'

    # Загрузка GT из JSON (исправленная)
    gt_boxes = []
    if gt_file is not None:
        try:
            # Gradio передаёт файл по-разному — пробуем оба варианта
            if hasattr(gt_file, 'read'):
                content = gt_file.read()
            elif hasattr(gt_file, 'name'):
                with open(gt_file.name, 'r', encoding='utf-8') as f:
                    content = f.read()
            else:
                content = str(gt_file)
            gt_boxes = json.loads(content)
        except Exception as e:
            print(f"Ошибка чтения GT: {e}")
            gt_boxes = []

    if len(gt_boxes) > 0:
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        det_matched = np.zeros(len(boxes), dtype=bool)

        for i, gt in enumerate(gt_boxes):
            best_iou, best_j = 0, -1
            for j, dbox in enumerate(boxes):
                if det_matched[j]:
                    continue
                iou = compute_iou(gt, dbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou > 0.5:
                gt_matched[i] = True
                det_matched[best_j] = True
                cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])),
                              (int(gt[2]), int(gt[3])), (0, 255, 255), 2)
            else:
                cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])),
                              (int(gt[2]), int(gt[3])), (0, 0, 255), 2)

        for j, matched in enumerate(det_matched):
            if not matched:
                x1, y1, x2, y2 = map(int, boxes[j])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 2)

        missed = sum(~gt_matched)
        false_pos = sum(~det_matched)
        text += f'  |  Истинных: {len(gt_boxes)}, Пропуски: {missed}, Ложные: {false_pos}'

    cv2.putText(img_draw, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    record = {
        'timestamp': datetime.datetime.now().isoformat(),
        'count': count,
        'gt_count': len(gt_boxes) if gt_file else None,
        'text': text
    }
    with open(HISTORY_PATH, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

    return img_draw, text


if __name__ == '__main__':
    iface = gr.Interface(
        fn=process_image,
        inputs=[
            gr.Image(label="Изображение полки"),
            gr.Slider(0.1, 0.9, 0.3, label="Порог уверенности"),
            gr.File(label="Ground Truth (JSON, опционально)")
        ],
        outputs=[
            gr.Image(label="Результат"),
            gr.Text(label="Статистика")
        ],
        title="Подсчёт товаров на полке — PrPrac_v10 (SSD300)",
        description="Модель: SSD300 (VGG16, 50 эпох). Загрузите фото полки и JSON из gt_json/"
    )
    iface.launch()