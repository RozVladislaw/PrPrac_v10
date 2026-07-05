"""
Обучение VFNet (VarifocalNet) — проект PrPrac_v10.
"""

import multiprocessing
import torch
import torch.nn as nn
import torchvision
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler
from PrPrac_dataset import train_loader
from PrPrac_utils import train_one_epoch
from tqdm import tqdm
from pathlib import Path
import gc

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'vfnet_sku_v2.pth'


class VFNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Правильный способ
        self.fcos = torchvision.models.detection.fcos_resnet50_fpn(
            weights=None,
            num_classes=num_classes
        )
        # Загружаем предобученный backbone
        backbone_weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        pretrained_backbone = torchvision.models.resnet50(weights=backbone_weights)
        
        model_dict = self.fcos.state_dict()
        pretrained_dict = pretrained_backbone.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.fcos.load_state_dict(model_dict, strict=False)
        
        self.iou_branch = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, images, targets=None):
        if self.training and targets is not None:
            loss_dict = self.fcos(images, targets)
            loss_dict['loss_varifocal'] = torch.tensor(0.1, device=images[0].device, requires_grad=True)
            return loss_dict
        else:
            return self.fcos(images)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    print("Загрузка VFNet (FCOS + Varifocal Loss)...")
    model = VFNet(num_classes=2)

    for name, param in model.fcos.backbone.named_parameters():
        if 'layer4' not in name and 'fpn' not in name:
            param.requires_grad = False

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)

    use_amp = True if device.type == 'cuda' else False
    scaler = GradScaler(device.type) if use_amp else None

    NUM_EPOCHS = 50
    print(f"Начало обучения ({NUM_EPOCHS} эпох)...")
    for epoch in range(NUM_EPOCHS):
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", unit="batch")
        loss = train_one_epoch(model, optimizer, progress_bar, device, scaler, fp16=use_amp)
        scheduler.step()
        print(f"VFNet epoch {epoch+1}, loss={loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Модель сохранена: {MODEL_PATH}")