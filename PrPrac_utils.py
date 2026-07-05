"""
Утилита обучения для проекта PrPrac_v10.
Содержит функцию train_one_epoch() с поддержкой
Automatic Mixed Precision (AMP) для ускорения обучения на GPU.
"""

import torch
from torch.amp import autocast, GradScaler

def train_one_epoch(model, optimizer, data_loader, device, scaler=None, fp16=True):
    """
    Обучает модель одну эпоху.
    Параметры:
    - model: модель PyTorch
    - optimizer: оптимизатор
    - data_loader: загрузчик данных
    - device: устройство (cuda / cpu)
    - scaler: GradScaler для AMP (опционально)
    - fp16: флаг использования смешанной точности
    Возвращает среднюю функцию потерь за эпоху.
    """
    model.train()
    total_loss = 0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        if fp16 and scaler is not None:
            with autocast(device_type=device.type):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()

        total_loss += losses.item()
    return total_loss / len(data_loader)