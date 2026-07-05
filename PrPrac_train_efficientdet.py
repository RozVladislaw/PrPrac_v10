"""
Обучение EfficientDet-D0 (SSDLite + MobileNetV3-Large) — проект PrPrac_v10.
"""

import multiprocessing
import torch
import torchvision
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler
from PrPrac_dataset import train_loader
from PrPrac_utils import train_one_epoch
from tqdm import tqdm
from pathlib import Path
import gc

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'efficientdet_sku_v2.pth'

if __name__ == '__main__':
    multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    print("Загрузка EfficientDet-D0 (SSDLite + MobileNetV3)...")
    
    # Используем weights=None и загружаем предобученные веса отдельно
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=None,
        num_classes=2
    )
    
    # Загружаем предобученный backbone вручную
    backbone_weights = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
    pretrained_backbone = torchvision.models.mobilenet_v3_large(weights=backbone_weights)
    
    # Копируем веса backbone
    model_dict = model.state_dict()
    pretrained_dict = pretrained_backbone.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)

    for name, param in model.backbone.named_parameters():
        if 'features.12' not in name and 'features.13' not in name:
            param.requires_grad = False

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=0.0001, weight_decay=0.0001)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)

    use_amp = True if device.type == 'cuda' else False
    scaler = GradScaler(device.type) if use_amp else None

    NUM_EPOCHS = 50
    print(f"Начало обучения ({NUM_EPOCHS} эпох)...")
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        loss = train_one_epoch(model, optimizer, progress_bar, device, scaler, fp16=use_amp)
        scheduler.step()
        print(f"EfficientDet-D0 epoch {epoch+1}, loss={loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")