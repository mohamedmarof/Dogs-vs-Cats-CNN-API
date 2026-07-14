# 🐱🐶 Dogs vs Cats CNN API

API إنتاجي (production-ready) لتصنيف الصور بين قطط وكلاب، مبني بـ **FastAPI** ومدعوم بموديل **CNN** (EfficientNet-style) بدقة **96.80%** على بيانات الاختبار.

---

## 📋 المحتويات
- [نظرة عامة](#-نظرة-عامة)
- [المعمارية](#-المعمارية)
- [التشغيل محليًا](#-التشغيل-محليًا)
- [التشغيل عبر Docker](#-التشغيل-عبر-docker)
- [استخدام الـ API](#-استخدام-الـ-api)
- [الاختبارات](#-الاختبارات)
- [MLflow Tracking](#-mlflow-tracking)
- [النشر على AWS EC2](#-النشر-على-aws-ec2)
- [هيكل المشروع](#-هيكل-المشروع)

---

## 🎯 نظرة عامة

| | |
|---|---|
| **الموديل** | CNN مخصص (4 بلوكات على طراز EfficientNet) |
| **الدقة** | 96.80% (test accuracy) |
| **Input** | صورة RGB بحجم 224×224 |
| **Output** | Sigmoid (تصنيف ثنائي: قطة / كلب) |
| **Framework** | FastAPI + Uvicorn |
| **Serving** | Docker + Nginx (reverse proxy) |
| **Experiment Tracking** | MLflow |

---

## 🏗 المعمارية

```
Client → Nginx (reverse proxy) → FastAPI (Uvicorn/ASGI) → CNN Model
                                        ↓
                                     MLflow (tracking)
```

الموديل بيتحمل **مرة واحدة فقط** وقت بدء تشغيل السيرفر (عن طريق FastAPI lifespan events)، مش مع كل request، لتقليل زمن الاستجابة.

---

## 🚀 التشغيل محليًا

```bash
# 1. إنشاء بيئة افتراضية
python -m venv venv
source venv/bin/activate  # على Windows: venv\Scripts\activate

# 2. تثبيت المتطلبات
pip install -r requirements.txt

# 3. تأكد إن ملف الموديل موجود في model/cats_vs_dogs.keras

# 4. تشغيل السيرفر
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

السيرفر هيشتغل على: `http://localhost:8000`
Swagger UI: `http://localhost:8000/docs`

---

## 🐳 التشغيل عبر Docker

### باستخدام Docker مباشرة
```bash
docker build -t dogs-vs-cats-api .
docker run -p 8000:8000 dogs-vs-cats-api
```

### باستخدام Docker Compose (API + Nginx)
```bash
docker-compose up --build
```

- الـ API متاح مباشرة على: `http://localhost:8000`
- عبر Nginx: `http://localhost:80`

---

## 📡 استخدام الـ API

### `GET /health`
بيتأكد إن السيرفر شغال والموديل محمّل.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

### `POST /predict`
بياخد صورة ويرجع التصنيف.

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@sample_images/dog1.jpg"
```

```json
{
  "class_name": "dog",
  "confidence": 0.9432,
  "raw_score": 0.9432
}
```

**حدود الطلب:**
- أنواع الصور المسموحة: JPEG, PNG, WEBP
- الحجم الأقصى: 5MB

---

## 🧪 الاختبارات

```bash
python -m pytest test_api.py -v
```

الاختبارات بتغطي:
- ✅ `/health` endpoint
- ✅ Prediction بصورة صالحة
- ✅ رفض ملف مش صورة (400)
- ✅ رفض صورة تالفة (400)
- ✅ رفض ملف فارغ (400)
- ✅ رفض طلب بدون ملف (422)

الاختبارات بتستخدم **mock** للموديل، فمش محتاجة تحميل TensorFlow أو ملف الموديل الحقيقي لتشتغل (مناسبة لبيئات CI/CD).

---

## 📊 MLflow Tracking

عند بدء تشغيل السيرفر، بيتسجل run في MLflow يوثق نسخة الموديل المستخدمة.

```bash
mlflow ui --backend-store-uri ./mlruns
```

افتح: `http://localhost:5000`

---

## ☁️ النشر على AWS EC2

```bash
# 1. الاتصال بالـ instance
ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>

# 2. تثبيت Docker
sudo apt update && sudo apt install -y docker.io docker-compose-plugin
sudo usermod -aG docker $USER && newgrp docker

# 3. سحب المشروع
git clone https://github.com/mohamedmarof/Dogs-vs-Cats-CNN-API.git
cd Dogs-vs-Cats-CNN-API

# 4. تشغيل الحاويات
docker compose up -d --build

# 5. فتح الـ Security Group على البورت 80 (Nginx) أو 8000 (API مباشرة)
```

> ⚠️ **ملحوظة:** لو ملف الموديل (`.keras`) كبير الحجم، استخدم **Git LFS** لرفعه على GitHub، أو ارفعه مباشرة على الـ EC2 instance عبر `scp` بدل الـ git clone.

---

## 📁 هيكل المشروع

```
Dogs-vs-Cats-CNN-API/
│
├── app/
│   ├── main.py               # FastAPI app + endpoints
│   ├── predict.py            # منطق الـ inference
│   ├── model_loader.py       # تحميل الموديل (singleton)
│   ├── mlflow_logging.py     # تسجيل MLflow
│   ├── schemas.py            # Pydantic models
│   └── utils.py               # Preprocessing
│
├── model/
│   └── cats_vs_dogs.keras
│
├── sample_images/
├── mlruns/
│
├── Dockerfile
├── docker-compose.yml
├── nginx.conf
├── requirements.txt
├── test_api.py
├── train_model.ipynb
└── README.md
```

---

## 👤 المؤلف

**Mohamed Marof**
- GitHub: [github.com/mohamedmarof](https://github.com/mohamedmarof)
- LinkedIn: [linkedin.com/in/mohamed-marof](https://linkedin.com/in/mohamed-marof)
