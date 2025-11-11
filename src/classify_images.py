import os
import sys
import json
from pathlib import Path
import cv2
import imagehash
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import joblib
from config import CLIP_MODEL_NAME, CLASSIFIER_PATH, TRAIN_DATA_ROOT

# --- 1. ПАРАМЕТРЫ ---

# (!!!) Проверьте эти два пути перед запуском
# Путь к папке с файлами модели CLIP (которую вы скачали)

# --- Настройки галереи ---
TOP_N_PER_CATEGORY = 2
GALLERY_ORDER = [
    "Экстерьер/Вид", "Бассейн", "Гостиная", "Кухня",
    "Спальня", "Ванная"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Проверка аргумента командной строки ---
if len(sys.argv) < 2:
    # Выводим ошибку в stderr в формате JSON, если n8n ее перехватит
    print(json.dumps({"error": "Usage: python classify_images.py <IMAGE_FOLDER>"}), file=sys.stderr)
    sys.exit(1)

IMAGE_FOLDER = Path(sys.argv[1])
if not IMAGE_FOLDER.is_dir():
    print(json.dumps({"error": f"Folder not found: {IMAGE_FOLDER}"}), file=sys.stderr)
    sys.exit(1)

# --- 2. ЗАГРУЗКА МОДЕЛЕЙ ---
try:
    # Загружаем CLIP из локальной папки
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    clip_model.eval()

    # Загружаем наш обученный классификатор
    clf_bundle = joblib.load(CLASSIFIER_PATH)
    clf = clf_bundle["clf"]
except Exception as e:
    print(json.dumps({"error": f"Failed to load models: {e}"}), file=sys.stderr)
    sys.exit(1)


def calculate_quality(image_path: Path) -> float:
    """(п.3 ТЗ) Вычисляет резкость и контраст (с фиксом кириллицы)."""
    try:
        # Читаем файл как байты, Python это делает корректно
        with open(str(image_path), "rb") as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)

        # Декодируем байты в изображение с помощью OpenCV
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return 0.0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        contrast = np.std(gray)
        return float(sharpness + contrast)
    except Exception as e:
        # Добавим вывод ошибки, чтобы видеть, если что-то пошло не так
        print(f"  [Ошибка] Не удалось оценить качество {image_path}: {e}", file=sys.stderr)
        return 0.0

def calculate_hash(image_path: Path):
    """(п.2 ТЗ) Вычисляет 'отпечаток' фото."""
    try:
        img_pil = Image.open(image_path)
        return imagehash.phash(img_pil)
    except Exception:
        return None


def get_clip_embedding(image_path: Path) -> np.ndarray:
    """Получает embedding для 1 фото через CLIP."""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = clip_processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            emb = clip_model.get_image_features(**inputs)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten()
    except Exception:
        return None


def classify_image(image_path: Path) -> str:
    """(п.4 ТЗ) Классифицирует 1 фото (CLIP + LogReg) с учётом уверенности."""
    try:
        emb = get_clip_embedding(image_path)
        if emb is None:
            return "Другое"

        # predict_proba -> массив вероятностей по классам
        probs = clf.predict_proba([emb])[0]  # shape [n_classes]
        best_idx = np.argmax(probs)
        label = clf.classes_[best_idx]
        confidence = float(probs[best_idx])

        # МЯГКИЙ ПОРОГ: если модель сильно не уверена — считаем, что это "Другое"
        # (порог можно подбирать: 0.4, 0.5, 0.6...)
        MIN_CONFIDENCE = 0.45

        if confidence < MIN_CONFIDENCE:
            return "Другое"

        return label
    except Exception:
        return "Другое"


def classify_image_with_conf(image_path: Path):
    emb = get_clip_embedding(image_path)
    if emb is None:
        return "Другое", 0.0

    probs = clf.predict_proba([emb])[0]
    best_idx = np.argmax(probs)
    label = clf.classes_[best_idx]
    confidence = float(probs[best_idx])
    return label, confidence

# --- 4. ЭТАП 1: Дубликаты + Качество ---
all_image_data = []
seen_hashes = set()

for filename in os.listdir(IMAGE_FOLDER):
    fname_lower = filename.lower()
    if not (fname_lower.endswith(".jpeg") or fname_lower.endswith(".jpg")):
        continue

    file_path = IMAGE_FOLDER / filename

    img_hash = calculate_hash(file_path)
    if img_hash is None: continue
    if img_hash in seen_hashes: continue  # Пропуск дубликата
    seen_hashes.add(img_hash)

    quality_score = calculate_quality(file_path)

    all_image_data.append({
        "path": str(file_path),
        "hash": str(img_hash),
        "quality": quality_score,
    })

# --- 5. ЭТАП 2: Классификация (с новой моделью) ---
classified_gallery = {cat: [] for cat in GALLERY_ORDER + ["Другое", "План этажа"]}

for img_data in all_image_data:
    category_ru, conf = classify_image_with_conf(Path(img_data["path"]))
    img_data["category"] = category_ru
    img_data["confidence"] = conf
    if category_ru not in classified_gallery:
        # Если модель обучена на категориях, которых нет в GALLERY_ORDER,
        # (например, "Бассейн" не был обучен),
        # мы все равно их добавим, чтобы они не потерялись.
        classified_gallery[category_ru] = []

    classified_gallery[category_ru].append(img_data)

# --- 6. ЭТАП 3: Сборка финальной галереи ---
# --- 6. ЭТАП 3: Сборка финальной галереи ---
final_gallery = []

# 1. Обложка (по-прежнему по качеству)
cover_category_key = "Экстерьер/Вид"
cover = None

if classified_gallery.get(cover_category_key):
    classified_gallery[cover_category_key].sort(key=lambda x: x["quality"], reverse=True)
    if classified_gallery[cover_category_key]:
        cover = classified_gallery[cover_category_key][0]
elif classified_gallery.get("Бассейн"):
    classified_gallery["Бассейн"].sort(key=lambda x: x["quality"], reverse=True)
    if classified_gallery["Бассейн"]:
        cover = classified_gallery["Бассейн"][0]

if cover:
    final_gallery.append(cover)

# 2. Остальные категории
MIN_CONF_FOR_GALLERY = 0.25  # мягкий порог по уверенности

for category_name_ru in GALLERY_ORDER:
    category_images = classified_gallery.get(category_name_ru, [])
    if not category_images:
        continue

    # убираем обложку из списка, если она в этой категории
    if cover and cover["path"] in [img["path"] for img in category_images]:
        category_images = [img for img in category_images if img["path"] != cover["path"]]

    # 2.1. фильтр по уверенности (можно уменьшить/увеличить порог)
    confident_images = [img for img in category_images if img.get("confidence", 0.0) >= MIN_CONF_FOR_GALLERY]

    # если после фильтра пусто — используем все, но это крайний случай
    if not confident_images:
        confident_images = category_images

    # 2.2. сортировка: сначала по confidence, потом по quality
    confident_images.sort(
        key=lambda x: (x.get("confidence", 0.0), x["quality"]),
        reverse=True
    )

    # 2.3. добавляем не более TOP_N_PER_CATEGORY
    added = 0
    for img in confident_images:
        if added >= TOP_N_PER_CATEGORY:
            break
        final_gallery.append(img)
        added += 1


# --- 7. ВЫХОД: Печатаем JSON для n8n ---
result = {
    "total_unique_images": len(all_image_data),
    "final_gallery_count": len(final_gallery),
    "final_gallery": final_gallery,
    "all_classified_images": classified_gallery,  # Для отладки
}

# Выводим JSON в stdout
print(json.dumps(result, ensure_ascii=False, indent=2))