"""
Модуль датасета и загрузчиков данных для проекта PrPrac_v10.
Класс SKUDatasetV2: загрузка изображений 320x320, масштабирование аннотаций,
фильтрация повреждённых файлов, формирование target в формате torchvision.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from torchvision.transforms import functional as F

# ============================================================
# ПУТИ — АВТОМАТИЧЕСКОЕ ОПРЕДЕЛЕНИЕ
# ============================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / 'SKU110K_yolo_v2'

class SKUDatasetV2(Dataset):
    """
    Датасет для загрузки изображений товаров на полках.
    Изображения приводятся к размеру 320x320, аннотации масштабируются соответственно.
    """
    def __init__(self, img_dir, lbl_dir, size=320):
        """
        Параметры:
        - img_dir: путь к изображениям
        - lbl_dir: путь к аннотациям YOLO
        - size: целевой размер изображений (по умолчанию 320)
        """
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.size = size

        # Список всех .jpg файлов
        self.image_files = [f for f in self.img_dir.iterdir() if f.suffix == '.jpg']

        # Фильтрация повреждённых файлов
        self.valid_files = []
        for f in self.image_files:
            try:
                img = Image.open(f)
                img.verify()
                img = Image.open(f).convert("RGB")
                self.valid_files.append(f)
            except Exception as e:
                print(f"Пропущен повреждённый файл: {f.name} ({e})")
        self.image_files = self.valid_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        fname = self.image_files[idx]
        try:
            img = Image.open(fname).convert("RGB")
        except Exception:
            return self.__getitem__((idx + 1) % len(self.image_files))

        orig_w, orig_h = img.size

        # Изменение размера до 320x320
        img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)
        scale_x = self.size / orig_w
        scale_y = self.size / orig_h

        # Чтение аннотаций
        lbl_path = self.lbl_dir / (fname.stem + '.txt')
        boxes = []
        labels = []
        if lbl_path.exists():
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls, xc, yc, w, h = map(float, parts)
                    x1 = (xc - w/2) * orig_w * scale_x
                    y1 = (yc - h/2) * orig_h * scale_y
                    x2 = (xc + w/2) * orig_w * scale_x
                    y2 = (yc + h/2) * orig_h * scale_y
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append([x1, y1, x2, y2])
                    labels.append(1)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx]),
            'area': (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
                     if boxes.shape[0] > 0 else torch.tensor([]),
            'iscrowd': torch.zeros((len(labels),), dtype=torch.int64)
        }
        img = F.to_tensor(img)
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


# Инициализация датасетов и загрузчиков
train_dataset = SKUDatasetV2(DATA_DIR/'images'/'train_sub', DATA_DIR/'labels'/'train_sub', size=320)
val_dataset   = SKUDatasetV2(DATA_DIR/'images'/'val_sub',   DATA_DIR/'labels'/'val_sub',   size=320)
test_dataset  = SKUDatasetV2(DATA_DIR/'images'/'test_sub',  DATA_DIR/'labels'/'test_sub',  size=320)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True,  collate_fn=collate_fn, num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=2, shuffle=False, collate_fn=collate_fn, num_workers=0)

print(f"Датасет загружен: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")