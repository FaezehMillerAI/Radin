---
title: RADIN Academic Integrity Demo
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: gradio
app_port: 7860
pinned: false
---

# سامانه هوشمند «رادین» (RADIN) — نسخه دمو و ارزیابی کارگروه ایرانداک

پروتوتایپ عملیاتی پلتفرم چندلایه ارزیابی ریسک تولید ماشینی، سبک‌سنجی درون‌متنی، شواهد ترجمه ماشینی و ممیزی برخط استنادها در متون علمی فارسی.

## ساختار معماری پروژه

```text
radin-demo/
├── app/
│   ├── main.py                     # سرور FastAPI و مستندات Swagger برای اتصال به همانندجو
│   ├── config.py                   # تنظیمات GPU/CPU، مدل‌ها و آستانه‌های کالیبره‌شده
│   ├── schemas.py                  # ساختار داده‌ای گزارش تبیین‌پذیر
│   ├── data/
│   │   ├── demo_cases.json         # ۶ پرونده محک استاندارد برای ارائه زنده
│   │   └── citation_cache.json     # کش محلی برای تضمین سرعت و پایداری دمو
│   ├── pipeline/
│   │   ├── preprocessor.py         # استخراج PDF/DOCX/TXT و کشف حملات کاراکتری
│   │   ├── layer1_statistical.py   # لایه ۱: Perplexity (Qwen2.5-1.5B روی CUDA) و Burstiness
│   │   ├── layer2_stylometry.py    # لایه ۲: سبک‌سنجی فصلی، TTR و نوسان کلمات کارکردی
│   │   ├── layer3_crosslingual.py  # لایه ۳: شواهد ترجمه ماشینی و همسانی معنایی (LaBSE)
│   │   ├── layer4_citations.py     # لایه ۴: ممیزی زنده مراجع با Crossref و OpenAlex
│   │   └── aggregator.py           # تجمیع کالیبره‌شده شواهد و خروجی تبیین‌پذیر
│   └── static/                     # داشبورد تعاملی فارسی (RTL + Apache ECharts 5 + چاپ کارنامه)
├── tests/test_pipeline.py          # تست‌های خودکار ۶ سناریوی اصلی
├── Dockerfile                      # پیکربندی استقرار خودکار روی Hugging Face Spaces
├── requirements-web.txt            # وابستگی‌های سبک وب برای میزبانی رایگان CPU
├── RADIN_Colab_Demo.ipynb          # نوت‌بوک آماده اجرای GPU روی Google Colab
├── colab_launch.py                 # اسکریپت اجرای یک‌خطی در Google Colab Pro
└── requirements.txt                # وابستگی‌های کامل (شامل PyTorch و Transformers)
```

---

## ۱. اجرای سریع روی سیستم شخصی یا سرور (برای تست فوری)

### الف) حالت سبک (بدون دانلود مدل‌های سنگین، مناسب مک/لپ‌تاپ و تست سریع)
```bash
cd "radin-demo"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
RADIN_LIGHT_MODE=1 uvicorn app.main:app --host 0.0.0.0 --port 8000
```
سپس در مرورگر باز کنید: `http://localhost:8000` (و مستندات API در `http://localhost:8000/docs`)

### ب) حالت کامل روی سرور دارای کارت گرافیک NVIDIA (CUDA)
در صورت وجود GPU با حافظه حداقل ۸ گیگابایت (مانند RTX 3060/4090، T4، L4 یا A100)، سامانه به‌صورت خودکار مدل‌های `Qwen/Qwen2.5-1.5B`، `Qwen/Qwen2.5-1.5B-Instruct` و `sentence-transformers/LaBSE` را بارگذاری می‌کند:
```bash
RADIN_LIGHT_MODE=0 uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## ۲. اجرای روز ارائه در Google Colab Pro (با GPU)

1. پوشه `radin-demo` را در Google Drive آپلود کنید یا کلون بگیرید.
2. در یک نوت‌بوک با Runtime از نوع **GPU (T4 / L4 / A100)** اجرا کنید:
```python
%cd /content/drive/MyDrive/radin-demo
!pip install -q -r requirements.txt pyngrok
import os
os.environ["NGROK_AUTHTOKEN"] = "YOUR_NGROK_TOKEN"
!python colab_launch.py
```
لینک عمومی `https://....ngrok-free.app` بلافاصله در خروجی چاپ می‌شود و در جلسه مجازی قابل ارائه است.

---

## ۳. اجرای تست‌های خودکار

```bash
RADIN_LIGHT_MODE=1 pytest -v tests/test_pipeline.py
```

---

## ۴. استقرار آنلاین دائمی روی GitHub و Hugging Face Spaces (در ۳ دقیقه)

1. یک مخزن (Repository) جدید در GitHub بسازید و این ریپازیتوری محلی را به آن `push` کنید:
```bash
git remote add origin https://github.com/YOUR_USERNAME/radin-demo.git
git push -u origin main
```
2. وارد [huggingface.co/spaces](https://huggingface.co/spaces) شوید و **Create new Space** را بزنید:
   * **Space name:** `radin-demo`
   * **SDK:** `Docker` (Blank)
   * **Space hardware:** `CPU basic (16GB RAM - Free)`
3. در Space ساخته‌شده، فایل‌های این پوشه را از طریق Git یا **Files ← Upload files** آپلود کنید؛ پلتفرم به‌صورت خودکار با `Dockerfile` پروژه را بیلد کرده و لینک دائمی وب (`https://huggingface.co/spaces/YOUR_USERNAME/radin-demo`) را تحویل می‌دهد.

---

## ۵. سناریوی پیشنهادی ارائه ۱۰ دقیقه‌ای به کارگروه ایرانداک

1. **شروع با سناریوی ۱ (متن اصیل پیش از ۲۰۲۲):** نشان دهید سامانه روی متن انسانی اصیل و مراجع واقعی نرخ مثبت کاذب ایجاد نمی‌کند (ریسک پایین).
2. **سناریوی ۴ (متن انسانی ویراستاری‌شده با AI):** تمایز «ویراستاری مجاز» از «تولید ماشینی» را به عنوان بلوغ علمی طرح نمایش دهید (ریسک متوسط).
3. **سناریوی ۲ و ۳ (AI خام و ترجمه معکوس انگلیسی←فارسی):** هایلایت بندبه‌بند شواهد و نمودار راداری ۴ لایه را نشان دهید.
4. **سناریوی ۵ (استنادهای جعلی):** برگ برنده دمو! تایید مراجع واقعی با لینک DOI و کشف خودکار مراجع موهوم در جدول ممیزی.
5. **سناریوی ۶ (حمله متخاصم با کاراکتر نامرئی و سیریلیک):** نمایش بنر هشدار امنیتی سامانه در کشف ترفندهای دور زدن.
6. **آزمون آزاد داوران + نمایش `/docs`:** از داوران بخواهید یک فایل PDF یا متن دلخواه بدهند تا به‌صورت زنده تحلیل شود و در پایان تب Swagger (`/docs`) را برای اثبات آمادگی اتصال به «همانندجو» نشان دهید.
