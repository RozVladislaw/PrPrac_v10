"""
Конвертер аннотаций YOLO в JSON для демо-приложения PrPrac_v10.
Преобразует нормализованные координаты из .txt файлов в абсолютные
и сохраняет в формате JSON, совместимом с PrPrac_demo_app.py.
"""

from pathlib import Path
import json
from PIL import Image

# ============================================================
# ПУТИ (автоматическое определение папки проекта)
# ============================================================
BASE_DIR = Path(__file__).parent
LABELS_DIR = BASE_DIR / 'SKU110K_yolo_v2' / 'labels' / 'test_sub'
IMAGES_DIR = BASE_DIR / 'SKU110K_yolo_v2' / 'images' / 'test_sub'
OUTPUT_DIR = BASE_DIR / 'gt_json'

# Создаём папку для JSON-файлов
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# КОНВЕРТАЦИЯ
# ============================================================

# Получаем список всех тестовых изображений
images = sorted(IMAGES_DIR.glob('*.jpg'))
print(f"Найдено {len(images)} тестовых изображений")
print(f"Папка аннотаций: {LABELS_DIR}")
print(f"Папка для JSON: {OUTPUT_DIR}")
print()

converted = 0
skipped = 0

for img_path in images:  # Конвертируем ВСЕ изображения
    img_name = img_path.stem  # имя файла без расширения
    label_path = LABELS_DIR / f"{img_name}.txt"
    
    # Пропускаем, если нет файла аннотации
    if not label_path.exists():
        skipped += 1
        continue
    
    # Получаем реальные размеры изображения
    try:
        img = Image.open(img_path)
        w, h = img.size
    except Exception as e:
        print(f"Ошибка чтения {img_name}.jpg: {e}")
        skipped += 1
        continue
    
    # Читаем аннотации YOLO и конвертируем в абсолютные координаты
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            
            # Формат YOLO: class x_center y_center width height
            cls, xc, yc, bw, bh = map(float, parts)
            
            # Конвертация из нормализованных координат в абсолютные
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            
            # Проверка на корректность
            if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
                boxes.append([x1, y1, x2, y2])
    
    # Сохраняем JSON
    json_path = OUTPUT_DIR / f"{img_name}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(boxes, f, ensure_ascii=False)
    
    converted += 1
    if converted % 10 == 0:  # Выводим прогресс каждые 10 файлов
        print(f"Обработано: {converted}...")

print()
print("=" * 50)
print(f"ГОТОВО!")
print(f"Конвертировано: {converted} файлов")
print(f"Пропущено: {skipped} файлов")
print(f"JSON-файлы сохранены в: {OUTPUT_DIR}")
print()
print("Использование в демо:")
print("1. Запустите: python PrPrac_demo_app.py")
print("2. Загрузите изображение из SKU110K_yolo_v2/images/test_sub/")
print("3. Загрузите соответствующий JSON из gt_json/")
print("4. Нажмите Submit")
print()
print("Цвета на результате:")
print("  Зелёный  - детекции модели")
print("  Жёлтый   - правильные (совпало с JSON)")
print("  Красный  - пропущенные")
print("  Синий    - ложные срабатывания")
print("=" * 50)