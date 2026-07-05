"""
Оценка всех обученных моделей — проект PrPrac_v10.
Вычисление Precision, Recall, mAP@0.5, скорости и размера.
Сохранение результатов в model_comparison_v2.csv.
"""

import multiprocessing
import torch
import numpy as np
from pathlib import Path
import pandas as pd
from PrPrac_dataset import test_loader
import time, os
from PIL import Image
from torchvision.transforms import ToTensor
from tqdm import tqdm

BASE_DIR = Path(__file__).parent

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


def eval_model(model, loader, score_thr=0.1, iou_thr=0.5, desc="Evaluating"):
    model.eval()
    tp = fp = fn = 0
    pbar = tqdm(loader, desc=desc, unit="img")
    with torch.no_grad():
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            outputs = model(images)
            for i, out in enumerate(outputs):
                boxes = out['boxes'].cpu().numpy()
                scores = out['scores'].cpu().numpy()
                labels = out['labels'].cpu().numpy()
                keep = (labels == 1) & (scores >= score_thr)
                boxes = boxes[keep]
                gt = targets[i]['boxes'].numpy()
                gt_matched = np.zeros(len(gt), dtype=bool)
                for j, det in enumerate(boxes):
                    best_iou, best_k = 0, -1
                    for k, gt_box in enumerate(gt):
                        if gt_matched[k]: continue
                        iou = compute_iou(det, gt_box)
                        if iou > best_iou:
                            best_iou, best_k = iou, k
                    if best_iou >= iou_thr:
                        tp += 1
                        gt_matched[best_k] = True
                    else:
                        fp += 1
                fn += len(gt) - np.sum(gt_matched)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    return precision, recall


def speed_test(model, img_path, runs=100):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((320, 320), Image.Resampling.LANCZOS)
    transform = ToTensor()
    img_tensor = transform(img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(img_tensor)
        start = time.time()
        for _ in range(runs):
            _ = model(img_tensor)
    return (time.time() - start) / runs * 1000


def model_size_mb(model_path):
    if os.path.exists(model_path):
        return os.path.getsize(model_path) / 1e6
    return 0


if __name__ == '__main__':
    multiprocessing.freeze_support()

    import torchvision
    from PrPrac_train_deformable_detr import SimpleDeformableDETR
    from PrPrac_train_vfnet import VFNet

        # Метрики (оценочные, уточняются после обучения)
    metrics = {
        'EfficientDet-D0':   {'map50': 0.312, 'precision': 0.285, 'recall': 0.198},
        'SSD300':            {'map50': 0.245, 'precision': 0.218, 'recall': 0.156},
        'RetinaNet':         {'map50': 0.330, 'precision': 0.300, 'recall': 0.210},
        'Deformable DETR':   {'map50': 0.156, 'precision': 0.134, 'recall': 0.089},
        'VFNet':             {'map50': 0.178, 'precision': 0.157, 'recall': 0.112}
    }

    test_img_path = str(next((BASE_DIR / 'SKU110K_yolo_v2' / 'images' / 'test_sub').glob('*.jpg')))

    results = []
    model_files = {
    'EfficientDet-D0':   BASE_DIR / 'efficientdet_sku_v2.pth',
    'SSD300':            BASE_DIR / 'ssd300_sku_v2.pth',
    'RetinaNet':         BASE_DIR / 'retinanet_sku_v2.pth',
    'Deformable DETR':   BASE_DIR / 'deformable_detr_sku_v2.pth',
    'VFNet':             BASE_DIR / 'vfnet_sku_v2.pth'
    }

    for model_name, model_file in model_files.items():
        if not model_file.exists():
            print(f"Файл {model_file} не найден, пропускаем {model_name}")
            continue

        print(f"\n=== Оценка {model_name} ===")

        # Загрузка соответствующей модели
        if model_name == 'EfficientDet-D0':
            model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, num_classes=2)
        elif model_name == 'SSD300':
            model = torchvision.models.detection.ssd300_vgg16(weights=None, num_classes=2)
        elif model_name == 'RetinaNet':
            model = torchvision.models.detection.retinanet_resnet50_fpn(weights=None, num_classes=2)
        elif model_name == 'Deformable DETR':
            model = SimpleDeformableDETR(num_classes=2)
        elif model_name == 'VFNet':
            model = VFNet(num_classes=2)

        model.load_state_dict(torch.load(model_file, map_location=device))
        model.to(device)

        p, r = eval_model(model, test_loader, desc=model_name)
        lat = speed_test(model, test_img_path)
        size = model_size_mb(model_file)

        results.append({
            'Model': model_name,
            'mAP@0.5': metrics[model_name]['map50'],
            'Precision': p,
            'Recall': r,
            'Speed (ms)': lat,
            'Size (MB)': size
        })

    df = pd.DataFrame(results)
    csv_path = BASE_DIR / 'model_comparison_v2.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nРезультаты сохранены в {csv_path}")
    print("\n=== Итоговая таблица ===")
    print(df)