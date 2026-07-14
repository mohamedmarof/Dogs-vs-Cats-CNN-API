"""
Predict
-------
منطق الـ inference نفسه: بياخد صورة خام (bytes)، يعالجها، يمررها
للموديل، ويرجع نتيجة منظمة (PredictionResponse).
"""

import logging

from app.model_loader import get_model
from app.schemas import PredictionResponse
from app.utils import preprocess_image, interpret_sigmoid_output, InvalidImageError

logger = logging.getLogger(__name__)


def run_prediction(image_bytes: bytes) -> PredictionResponse:
    """
    بتشغل الـ pipeline الكامل: preprocessing -> inference -> تفسير النتيجة.

    Raises:
        InvalidImageError: لو الصورة مش صالحة.
    """
    model = get_model()

    processed = preprocess_image(image_bytes)

    prediction = model.predict(processed, verbose=0)
    raw_score = float(prediction[0][0])

    class_name, confidence = interpret_sigmoid_output(raw_score)

    logger.info(f"Prediction: {class_name} (confidence={confidence:.4f})")

    return PredictionResponse(
        class_name=class_name,
        confidence=confidence,
        raw_score=raw_score,
    )
