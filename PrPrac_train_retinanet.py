"""
Обучение RetinaNet (ResNet50 + FPN) — проект PrPrac_v10.
Архитектура: torchvision.models.detection.retinanet_resnet50_fpn
Эпох: 50 | Оптимизатор: SGD (lr=0.01) | Планировщик: StepLR (step_size=10)
"""

import multiprocessing
import torch
import torchvision
from torchvision.models.detection.retinanet import RetinaNetHead
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.amp import GradScaler
from PrPrac_dataset import train_loader
from PrPrac_utils import train_one_epoch
from tqdm import tqdm
from pathlib import Path
import gc

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'retinanet_sku_v2.pth'

if __name__ == '__main__':
    multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    print("Загрузка RetinaNet (ResNet50 + FPN)...")

    # Загружаем модель без предобученных весов головы
    model = torchvision.models.detection.retinanet_resnet50_fpn(
        weights=None,
        num_classes=2
    )

    # Загружаем предобученный backbone
    backbone_weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    pretrained_backbone = torchvision.models.resnet50(weights=backbone_weights)

    # Копируем веса backbone
    model_dict = model.state_dict()
    pretrained_dict = pretrained_backbone.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)

    # Заменяем голову на 2 класса
    num_anchors = model.head.classification_head.num_anchors
    in_channels = model.backbone.out_channels
    model.head = RetinaNetHead(in_channels, num_anchors, 2)

    # Заморозка нижних слоёв
    for name, param in model.backbone.named_parameters():
        if 'layer4' not in name and 'fpn' not in name:
            param.requires_grad = False

    model.to(device)

    # Оптимизатор и планировщик
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=0.01, momentum=0.9, weight_decay=0.0005)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

    # AMP для ускорения на GPU
    use_amp = True if device.type == 'cuda' else False
    scaler = GradScaler(device.type) if use_amp else None

    # Цикл обучения
    NUM_EPOCHS = 50
    print(f"Начало обучения ({NUM_EPOCHS} эпох)...")
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        loss = train_one_epoch(model, optimizer, progress_bar, device, scaler, fp16=use_amp)
        scheduler.step()
        print(f"RetinaNet epoch {epoch+1}, loss={loss:.4f}")

    # Сохранение весов
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")