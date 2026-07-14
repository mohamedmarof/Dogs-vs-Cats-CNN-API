# ---------- Stage 1: Builder ----------
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt .

RUN pip install --no-cache-dir --user -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.11-slim

# مستخدم غير root لدواعي الأمان
RUN useradd --create-home appuser

WORKDIR /code

# نسخ المكتبات المثبتة من مرحلة الـ builder فقط (بدون build tools)
COPY --from=builder /root/.local /home/appuser/.local

COPY ./app ./app
COPY ./model ./model

ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN chown -R appuser:appuser /code
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
