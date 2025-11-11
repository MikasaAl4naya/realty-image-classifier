from pathlib import Path

# По умолчанию: имя модели с Hugging Face — она сама скачается
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Путь к файлу классификатора (joblib)
BASE_DIR = Path(__file__).resolve().parent.parent  # корень репо
CLASSIFIER_PATH = BASE_DIR / "models" / "clip_room_classifier.joblib"

# Можно добавить дефолтные пути к TRAIN_DATA и т.п. (для train-скрипта)
TRAIN_DATA_ROOT = BASE_DIR / "TRAIN_DATA"
