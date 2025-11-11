import os
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.linear_model import LogisticRegression
import joblib

from config import CLIP_MODEL_NAME, CLASSIFIER_PATH, TRAIN_DATA_ROOT

# !!! ВАЖНО: Сопоставьте имена папок с русскими метками
FOLDER_TO_LABEL = {
    "kitchen": "Кухня",
    "living_room": "Гостиная",
    "bedroom": "Спальня",
    "bathroom": "Ванная",
    "pool": "Бассейн",
    "exterior": "Экстерьер/Вид",
    "plan": "План этажа",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Загружаем CLIP-модель {CLIP_MODEL_NAME}...")
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model.eval()
print(f"CLIP загружен. Используем устройство: {DEVICE}\n")


def iter_images_in_folder(folder: Path):
    """Находит все картинки в папке, включая подпапки."""
    exts = (".jpg", ".jpeg", ".png", ".webp")
    for root, _, files in os.walk(folder):
        for fname in files:
            if fname.lower().endswith(exts):
                yield Path(root) / fname


def get_image_embedding(path: Path) -> np.ndarray | None:
    """Получает векторное представление (embedding) для одного фото."""
    try:
        image = Image.open(path).convert("RGB")
        inputs = clip_processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            emb = clip_model.get_image_features(**inputs)
        # L2-нормализация
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten()
    except Exception as e:
        print(f" [Ошибка] Не удалось обработать {path}: {e}")
        return None


# --- 3. СБОР ОБУЧАЮЩЕЙ ВЫБОРКИ ---
X = []
y = []
print("Собираем обучающую выборку (это может занять время)...")

for folder_name, label in FOLDER_TO_LABEL.items():
    folder_path = TRAIN_DATA_ROOT / folder_name
    if not folder_path.is_dir():
        print(f"[ВНИМАНИЕ] Папка {folder_path} не найдена, пропускаем категорию '{label}'")
        continue

    count = 0
    for img_path in iter_images_in_folder(folder_path):
        emb = get_image_embedding(img_path)
        if emb is not None:
            X.append(emb)
            y.append(label)
            count += 1

    if count > 0:
        print(f"Категория '{label}': {count} изображений обработано.")
    else:
        print(f"[ВНИМАНИЕ] В папке {folder_path} не найдено фото для категории '{label}'.")

if len(y) == 0:
    raise RuntimeError("Не найдено ни одной размеченной картинки. Заполни папки TRAIN_DATA и перезапусти.")

X = np.array(X)
y = np.array(y)

print(f"\nВсего обучающих примеров: {len(y)}")

# --- 4. ОБУЧЕНИЕ КЛАССИФИКАТОРА ---
print("\nОбучаем LogisticRegression на embedding'ах CLIP...")
clf = LogisticRegression(
    max_iter=1000,
    n_jobs=-1,
    multi_class="auto",
    # при сильном дисбалансе классов можно включить:
    # class_weight="balanced",
)
clf.fit(X, y)
print("Обучение завершено.\n")

# --- 5. СОХРАНЕНИЕ ---
# Создадим директорию, если что
CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "clf": clf,
        "clip_model_name": CLIP_MODEL_NAME,
        "labels": sorted(list(set(y))),
    },
    CLASSIFIER_PATH,
)
print(f"Модель сохранена в {CLASSIFIER_PATH}")
print("Обучение полностью завершено!")
