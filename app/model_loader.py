"""
Model Loader
------------
مسؤول عن تحميل موديل الـ CNN مرة واحدة بس (وقت startup السيرفر)
عشان نتفادى تحميله من جديد مع كل request، وده بيوفر وقت واستهلاك
memory بشكل كبير.
"""

import logging
from pathlib import Path
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "cats_vs_dogs.keras"
MODEL_VERSION = "1.0.0"


class ModelNotFoundError(Exception):
    """بترفع لو ملف الموديل مش موجود في المسار المتوقع."""


@lru_cache(maxsize=1)
def get_model() -> Any:
    """
    بترجع نسخة واحدة (cached) من الموديل.

    استخدام lru_cache هنا بيضمن إن الموديل يتحمل مرة واحدة بس
    طول عمر الـ process، حتى لو الـ function اتنادت من أكتر من مكان.

    ملحوظة: استيراد tensorflow بيتم هنا جوه الفانكشن (lazy import)
    مش أعلى الملف، عشان أي جزء من الـ app مش محتاج للموديل
    (زي الاختبارات أو أدوات الـ CLI) ميضطرش يحمّل tensorflow كامل.
    """
    if not MODEL_PATH.exists():
        raise ModelNotFoundError(
            f"الموديل مش موجود في المسار: {MODEL_PATH}. "
            "تأكد إنك حاطط ملف cats_vs_dogs.keras في مجلد model/."
        )

    from tensorflow.keras.models import load_model as keras_load_model

    logger.info(f"جاري تحميل الموديل من: {MODEL_PATH}")
    model = keras_load_model(MODEL_PATH)
    logger.info("تم تحميل الموديل بنجاح ✅")
    return model


def is_model_loaded() -> bool:
    """بتتأكد هل الموديل اتحمل فعلاً في الـ cache ولا لسه."""
    return get_model.cache_info().currsize > 0
