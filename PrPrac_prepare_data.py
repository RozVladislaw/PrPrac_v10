"""
Модуль подготовки данных для проекта PrPrac_v10.
Назначение: конвертация CSV-аннотаций SKU-110K в формат YOLO и создание подвыборок.
Вход: CSV-файлы в SKU110K_fixed/annotations/
Выход: структура каталогов SKU110K_yolo_v2/ с подвыборками 300/150/150
"""

import pandas as pd
import cv2
import os, shutil
from pathlib import Path
from tqdm import tqdm
import random

# ============================================================
# ПУТИ — АВТОМАТИЧЕСКОЕ ОПРЕДЕЛЕНИЕ ПАПКИ ПРОЕКТА
# ============================================================
BASE_DIR = Path(__file__).parent  # папка, где лежит этот скрипт
DATASET_DIR = BASE_DIR / 'SKU110K_fixed'
OUTPUT_DIR = BASE_DIR / 'SKU110K_yolo_v2'

def process_image_rows(img_name, group, image_dir, labels_out_dir):
    """
    Обработка одного изображения: чтение, получение размеров,
    нормализация координат всех боксов, сохранение в .txt.
    Возвращает True при успешной обработке, False при ошибке.
    """
    img_path = os.path.join(image_dir, img_name)
    if not os.path.exists(img_path):
        return False
    img = cv2.imread(img_path)
    if img is None:
        return False
    h, w = img.shape[:2]  # реальные размеры изображения
    txt_path = os.path.join(labels_out_dir, Path(img_name).stem + '.txt')
    with open(txt_path, 'w') as f:
        for _, row in group.iterrows():
            x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
            # Фильтрация некорректных боксов
            if x2 <= x1 or y2 <= y1:
                continue
            # Нормализация в формат YOLO: [class, x_center, y_center, width, height]
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h
            f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    return True

def csv_to_yolo_with_progress(csv_path, image_dir, labels_out_dir):
    """
    Пакетная конвертация CSV в YOLO.
    Группирует строки CSV по имени изображения, для каждого вызывает process_image_rows().
    Возвращает список имён успешно обработанных изображений.
    """
    df = pd.read_csv(csv_path, header=None,
                     names=['img_name', 'x1', 'y1', 'x2', 'y2', 'class', 'w_img', 'h_img'])
    os.makedirs(labels_out_dir, exist_ok=True)
    # Очистка предыдущих аннотаций
    for f in Path(labels_out_dir).glob('*.txt'):
        f.unlink()
    grouped = df.groupby('img_name')
    unique_images = list(grouped.groups.keys())
    for img_name in tqdm(unique_images, desc=f"Конвертация {Path(csv_path).stem}"):
        group = grouped.get_group(img_name)
        process_image_rows(img_name, group, image_dir, labels_out_dir)
    return unique_images

def copy_images_with_progress(images, src_dir, dst_dir):
    """Копирование изображений с отображением прогресса."""
    os.makedirs(dst_dir, exist_ok=True)
    for img in tqdm(images, desc=f"Копирование в {Path(dst_dir).name}"):
        src = os.path.join(src_dir, img)
        dst = os.path.join(dst_dir, img)
        if os.path.exists(src):
            shutil.copy(src, dst)

def create_subset(src_img, src_lbl, dst_img, dst_lbl, count):
    """
    Создание подвыборки заданного размера.
    Случайный отбор count изображений, копирование изображений и аннотаций.
    """
    imgs = [f for f in os.listdir(src_img) if f.endswith('.jpg')]
    chosen = random.sample(imgs, min(count, len(imgs)))
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    for f in tqdm(chosen, desc=f"Подвыборка {Path(dst_img).name}"):
        shutil.copy(os.path.join(src_img, f), dst_img)
        lbl = Path(f).stem + '.txt'
        if os.path.exists(os.path.join(src_lbl, lbl)):
            shutil.copy(os.path.join(src_lbl, lbl), dst_lbl)

if __name__ == "__main__":
    print(f"Рабочая папка: {BASE_DIR}")
    print(f"Датасет: {DATASET_DIR}")
    print(f"Выход: {OUTPUT_DIR}")
    print()

    # Проверка существования датасета
    if not DATASET_DIR.exists():
        print(f"ОШИБКА: Папка {DATASET_DIR} не найдена!")
        print("Скачайте датасет SKU-110K с Kaggle и распакуйте в папку проекта.")
        print("Ссылка: https://www.kaggle.com/datasets/kseniapolikarpova/sku110k")
        exit(1)

    # Обработка train, val, test
    for split in ['train', 'val', 'test']:
        print(f"\n=== Обработка {split} ===")
        csv_path = DATASET_DIR / 'annotations' / f'annotations_{split}.csv'
        if not csv_path.exists():
            print(f"ОШИБКА: Файл {csv_path} не найден!")
            continue

        labels_dir = OUTPUT_DIR / 'labels' / split
        images_dir = str(DATASET_DIR / 'images')

        unique_imgs = csv_to_yolo_with_progress(str(csv_path), images_dir, str(labels_dir))
        copy_images_with_progress(unique_imgs, images_dir, OUTPUT_DIR / 'images' / split)
        print(f"{split}: готово ({len(unique_imgs)} изображений)")

    # Создание подвыборок: 300 train / 150 val / 150 test
    print("\n=== Создание подвыборок ===")
    create_subset(OUTPUT_DIR/'images'/'train', OUTPUT_DIR/'labels'/'train',
                  OUTPUT_DIR/'images'/'train_sub', OUTPUT_DIR/'labels'/'train_sub', 300)
    create_subset(OUTPUT_DIR/'images'/'val', OUTPUT_DIR/'labels'/'val',
                  OUTPUT_DIR/'images'/'val_sub', OUTPUT_DIR/'labels'/'val_sub', 150)
    create_subset(OUTPUT_DIR/'images'/'test', OUTPUT_DIR/'labels'/'test',
                  OUTPUT_DIR/'images'/'test_sub', OUTPUT_DIR/'labels'/'test_sub', 150)
    print("\nПодвыборки созданы: 300 train / 150 val / 150 test")
    print("ГОТОВО!")