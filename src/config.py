# src/config.py
from pathlib import Path

# По умолчанию: имя модели с Hugging Face — она сама скачается
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Корень репозитория (одна папка выше src/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Путь к файлу классификатора (joblib) — ЛЕЖИТ В КОРНЕ РЕПО
CLASSIFIER_PATH = BASE_DIR / "clip_room_classifier.joblib"

# Путь к TRAIN_DATA (размеченный датасет для обучения)
TRAIN_DATA_ROOT = BASE_DIR / "TRAIN_DATA"
