"""
Utils
-----
دوال مساعدة لمعالجة الصور قبل ما تدخل الموديل.

مهم جدًا: خطوات الـ preprocessing هنا لازم تكون *مطابقة تمامًا*
لخطوات الـ preprocessing اللي استخدمتها وقت تدريب الموديل
(نفس الـ input size، نفس طريقة الـ normalization).
"""

import io
import logging

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

IMG_SIZE = (224, 224)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


class InvalidImageError(Exception):
    """بترفع لو الملف المرفوع مش صورة صالحة."""


def validate_content_type(content_type: str | None) -> None:
    """بتتأكد إن نوع الملف المرفوع من الأنواع المسموح بيها."""
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidImageError(
            f"نوع الملف '{content_type}' غير مدعوم. "
            f"الأنواع المسموح بيها: {', '.join(ALLOWED_CONTENT_TYPES)}"
        )


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    بتاخد bytes الصورة الخام وترجع numpy array جاهز للـ inference.

    الخطوات:
    1. فتح الصورة والتأكد إنها صالحة
    2. تحويلها لـ RGB (احتياطًا لو كانت grayscale أو RGBA)
    3. عمل resize لـ 224x224
    4. تطبيع القيم (normalization) لتكون بين 0 و1
    5. إضافة batch dimension
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.verify()
        # لازم نعيد الفتح بعد verify() لأنها بتقفل الـ file pointer
        image = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("الملف المرفوع مش صورة صالحة أو تالف.") from exc

    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    array = np.array(image, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)  # (1, 224, 224, 3)

    return array


def interpret_sigmoid_output(raw_score: float, threshold: float = 0.5) -> tuple[str, float]:
    """
    بتحول قيمة الـ Sigmoid الخام لـ class_name + confidence.

    بافتراض إن ترتيب الـ classes وقت التدريب كان:
    0 -> cat, 1 -> dog (لازم تتأكد من ده حسب الـ class_indices بتاعتك
    وقت التدريب، عادة بتلاقيها في train_generator.class_indices)
    """
    if raw_score >= threshold:
        class_name = "dog"
        confidence = raw_score
    else:
        class_name = "cat"
        confidence = 1.0 - raw_score

    return class_name, float(confidence)
