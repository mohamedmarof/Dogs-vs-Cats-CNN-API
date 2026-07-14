"""
Main
----
نقطة الدخول الرئيسية للـ API. بيحتوي على:
- Lifespan event لتحميل الموديل مرة واحدة وقت الـ startup
- /predict endpoint
- /health endpoint
- Exception handlers موحّدة
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

from app.model_loader import get_model, is_model_loaded, ModelNotFoundError, MODEL_VERSION
from app.predict import run_prediction
from app.schemas import PredictionResponse, HealthResponse, ErrorResponse
from app.utils import validate_content_type, InvalidImageError
from app.mlflow_logging import log_model_startup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    بيتنفذ مرة واحدة وقت startup السيرفر: بيحمل الموديل قبل ما
    السيرفر يبدأ يستقبل requests، عشان أول request ميستناش تحميل الموديل.
    """
    logger.info("بدء تشغيل السيرفر... جاري تحميل الموديل")
    try:
        get_model()
        log_model_startup(MODEL_VERSION)
    except ModelNotFoundError as exc:
        logger.error(f"فشل تحميل الموديل: {exc}")
        # مش بنوقف السيرفر، لكن /health هيرجع model_loaded=False
    yield
    logger.info("إيقاف السيرفر...")


app = FastAPI(
    title="Dogs vs Cats CNN API",
    description="API لتصنيف الصور بين قطط وكلاب باستخدام CNN model",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """بيتأكد إن السيرفر شغال والموديل محمّل صح."""
    loaded = is_model_loaded()
    return HealthResponse(
        status="ok" if loaded else "error",
        model_loaded=loaded,
        model_version=MODEL_VERSION if loaded else None,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "صورة غير صالحة"},
        413: {"model": ErrorResponse, "description": "حجم الملف كبير جدًا"},
        500: {"model": ErrorResponse, "description": "خطأ داخلي في السيرفر"},
    },
    tags=["Prediction"],
)
async def predict(file: UploadFile = File(..., description="صورة قطة أو كلب")):
    """
    بتستقبل صورة، وترجع توقع الموديل (cat/dog) مع نسبة الثقة.
    """
    validate_content_type(file.content_type)

    image_bytes = await file.read()

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"حجم الملف أكبر من الحد المسموح ({MAX_FILE_SIZE_MB}MB)",
        )

    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="الملف المرفوع فارغ.",
        )

    try:
        result = run_prediction(image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )
    except Exception as exc:
        logger.exception("خطأ غير متوقع أثناء الـ prediction")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="حدث خطأ غير متوقع أثناء معالجة الصورة.",
        )

    return result


@app.exception_handler(InvalidImageError)
async def invalid_image_handler(request, exc: InvalidImageError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "invalid_image", "detail": str(exc)},
    )
