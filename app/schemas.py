"""
Pydantic Schemas
-----------------
بيحدد شكل الـ Request/Response بتاعة الـ API، وبيضمن إن أي بيانات
داخلة أو خارجة من الـ endpoints متوافقة مع الـ types المطلوبة.
"""

from pydantic import BaseModel, Field
from typing import Literal


class PredictionResponse(BaseModel):
    """
    شكل الـ response اللي هيرجع بعد نجاح عملية الـ prediction.
    """

    class_name: Literal["cat", "dog"] = Field(
        ..., description="الفئة المتوقعة: cat أو dog"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="نسبة الثقة في التوقع (0.0 - 1.0)"
    )
    raw_score: float = Field(
        ..., ge=0.0, le=1.0, description="القيمة الخام الراجعة من الـ Sigmoid"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "class_name": "dog",
                "confidence": 0.9432,
                "raw_score": 0.9432,
            }
        }
    }


class HealthResponse(BaseModel):
    """
    شكل الـ response بتاع /health endpoint.
    """

    status: Literal["ok", "error"]
    model_loaded: bool
    model_version: str | None = None


class ErrorResponse(BaseModel):
    """
    شكل موحّد لأي error بيرجع من الـ API.
    """

    error: str
    detail: str | None = None
