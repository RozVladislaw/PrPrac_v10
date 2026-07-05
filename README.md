# PrPrac_v10 — Подсчёт товаров на полке магазина

Лабораторная работа. Сравнение 5 архитектур детекторов на датасете SKU-110K.

## Модели
- EfficientDet-D0 (SSDLite + MobileNetV3)
- SSD300 (VGG16)
- RetinaNet (ResNet50 + FPN)
- Deformable DETR
- VFNet (VarifocalNet)

## Установка
pip install -r requirements.txt

## Подготовка данных
Скачайте датасет SKU-110K с Kaggle, распакуйте в папку проекта.
python PrPrac_prepare_data.py

## Обучение
python PrPrac_train_efficientdet.py
python PrPrac_train_ssd.py
python PrPrac_train_retinanet.py
python PrPrac_train_deformable_detr.py
python PrPrac_train_vfnet.py

## Оценка
python PrPrac_evaluate_all.py

## Отчёт
python PrPrac_make_report.py

## Демо
python PrPrac_demo_app.py