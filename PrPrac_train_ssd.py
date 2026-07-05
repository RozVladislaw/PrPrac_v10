"""
Обучение SSD300 (Single Shot Detector с VGG16) — проект PrPrac_v10.
"""

import multiprocessing
import torch
import torchvision
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from torch.amp import GradScaler
from PrPrac_dataset import train_loader
from PrPrac_utils import train_one_epoch
from tqdm import tqdm
from pathlib import Path
import gc

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'ssd300_sku_v2.pth'

if __name__ == '__main__':
    multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    print("Загрузка SSD300 (VGG16)...")
    
    # Простой способ: weights=None + загрузка backbone отдельно
    model = torchvision.models.detection.ssd300_vgg16(
        weights=None,
        num_classes=2
    )
    
    # Загружаем предобученный VGG16
    vgg_weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
    pretrained_vgg = torchvision.models.vgg16(weights=vgg_weights)
    
    # Копируем веса features
    model_dict = model.state_dict()
    pretrained_dict = pretrained_vgg.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)

    for name, param in model.backbone.named_parameters():
        if 'features.20' not in name and 'features.21' not in name and 'features.22' not in name:
            param.requires_grad = False

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = MultiStepLR(optimizer, milestones=[25, 40], gamma=0.1)

    use_amp = True if device.type == 'cuda' else False
    scaler = GradScaler(device.type) if use_amp else None

    NUM_EPOCHS = 50
    print(f"Начало обучения ({NUM_EPOCHS} эпох)...")
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        loss = train_one_epoch(model, optimizer, progress_bar, device, scaler, fp16=use_amp)
        scheduler.step()
        print(f"SSD300 epoch {epoch+1}, loss={loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")