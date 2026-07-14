"""
MLflow Logging
--------------
تسجيل بسيط لمعلومات الموديل ونشاط الـ API عبر MLflow.

ملحوظة: الاستخدام هنا للـ *tracking* بس (تسجيل معلومات/metrics)
مش للـ *serving* (الـ serving بيتم عن طريق FastAPI مباشرة).
"""

import logging

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "dogs-vs-cats-api"


def log_model_startup(model_version: str) -> None:
    """
    بتسجل run في MLflow وقت بدء تشغيل السيرفر، يوثق نسخة الموديل
    اللي بيتم استخدامها في هذا الـ deployment.

    الفانكشن دي fail-safe: لو MLflow مش شغال أو فيه مشكلة اتصال،
    بتسجل warning بس ومتوقفش السيرفر عن الشغل.
    """
    try:
        import mlflow

        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="api-startup"):
            mlflow.log_param("model_version", model_version)
            mlflow.log_param("event", "server_startup")
        logger.info("تم تسجيل بيانات الـ startup في MLflow ✅")
    except Exception as exc:
        logger.warning(f"تعذر تسجيل بيانات MLflow: {exc}")


def log_prediction(class_name: str, confidence: float) -> None:
    """
    بتسجل كل عملية prediction كـ run منفصل (اختياري، ممكن تستخدمها
    لو عايز تتبع توزيع الـ predictions بمرور الوقت).
    """
    try:
        import mlflow

        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="prediction", nested=False):
            mlflow.log_param("predicted_class", class_name)
            mlflow.log_metric("confidence", confidence)
    except Exception as exc:
        logger.warning(f"تعذر تسجيل الـ prediction في MLflow: {exc}")
