# AutoValue Egypt — Used Car Price Prediction (Regression ML)

> نظام متكامل لتوقع أسعار السيارات المستعملة في السوق المصري (**Hatla2ee Dataset**) باستخدام مسار تعلّم آلي خالٍ من تسريب البيانات (**Leak-Free ML Pipeline**) مع واجهة ويب تفاعلية احترافية مبنية بـ **Flask + HTML/CSS/JS** ونوتبوك مبسّط وشامل.

---

## 1. ملخص المشروع وأبرز النتائج

- **نوع المشكلة:** **Regression** (توقع قيمة رقمية متصلة وهي سعر السيارة بالجنيه المصري `Price_EGP`).
- **مصدر البيانات:** إعلانات حقيقية من سوق السيارات المصري (`hatla2ee_scraped_data.csv` — `33,559` إعلاناً خاماً).
- **حجم البيانات النظيفة:** **`20,436` سيارة فريدة** موزعة على **`99` ماركة** و **`834` موديلاً** و **`119` مدينة** و **`24` لوناً** (`0` قيم مفقودة).
- **تقسيم البيانات:** `80%` للتدريب (`16,348` سيارة) + `20%` للاختبار (`4,088` سيارة) + تحقق متقاطع **`5-Fold Cross-Validation`**.
- **النموذج الفائز:** **`Ensemble (XGBoost + HistGBM + Poly(2) Ridge)`** بأوزان `[0.35, 0.15, 0.50]`.
  - **`5-Fold CV R²`:** `0.8141 ± 0.0366`
  - **`Test R²` (على السعر الفعلي بالجنيه):** **`0.8024`** (`~80.24%`)
  - **`Test Log R²` (الدقة النسبية عبر الشرائح السعرية):** **`0.9024`** (`~90.24%`)
  - **`Test MAE`:** `143,822 EGP` | **`Test RMSE`:** `392,268 EGP` | **`MdAPE`:** `11.93%`

---

## 2. مراحل تنظيف البيانات (`clean_data.py`)

| المرحلة | عدد الصفوف | السبب الهندسي |
|---|---:|---|
| البيانات الخام (`hatla2ee_scraped_data.csv`) | `33,559` | بيانات مجمعة من إعلانات السوق المصري |
| إزالة التكرار بالرابط (`Item URL`) | `22,048` | منع وجود نفس الإعلان في التدريب والاختبار (Data Leakage) |
| استخراج الأرقام وحذف القيم المفقودة | ~`21,xxx` | تحويل `Price` و`Mileage` لأرقام واستخراج `Year` من اسم السيارة |
| استبعاد القيم غير المنطقية والشاذة | `20,436` | حذف الأسعار `< 20,000 EGP`، المسافات `> 600,000 KM`، والسنوات `> 2024` + فلتر `z-score > 2.8` على `log1p(Price)` داخل كل ماركة لحذف أخطاء "المقدم" والأصفار الزائدة |

---

## 3. هندسة الخصائص ومنع تسريب البيانات (`features.py`)

### الخصائص المشتقة (Row-Level Domain Features)
| الخاصية | المعادلة / الوصف | الفائدة |
|---|---|---|
| `Car_Age` | `2024 - Year` | قياس عمر السيارة مباشرةً |
| `Make_Model` | `Make + " \| " + Model` | تمييز كل طراز بدقة داخل الماركة |
| `Make_Era` | `Make + " \| " + ((Year // 5) * 5)` | التقاط الجيل الزمني لكل ماركة |
| `Model_Era` | `Make_Model + " \| " + ((Year // 3) * 3)` | التقاط أجيال كل موديل كل 3 سنوات |
| `KM_Per_Year` | `Mileage_KM / (Car_Age + 1)` | معدل الاستهلاك السنوي للسيارة |
| `Log_Mileage` | `np.log1p(Mileage_KM)` | تقليل أثر القيم الكبيرة جداً في العداد |
| `Is_Zero_KM` | `1` إذا كانت `Mileage_KM <= 1000` | تمييز السيارات شبه الزيرو |
| `Options_Count` | مجموع (`Automatic + AC + Power_Steering + Remote`) | قياس مستوى التجهيز الكلي (`0` إلى `4`) |

### قواعد منع تسريب البيانات (`Data Leakage Prevention`)
1. حذف التكرارات بالرابط قبل تقسيم البيانات.
2. تنفيذ `train_test_split(..., test_size=0.2, random_state=42)` قبل أي `StandardScaler` أو `OneHotEncoder` أو `TargetEncoder`.
3. تغليف جميع خطوات التحويل داخل `sklearn.pipeline.Pipeline` و`ColumnTransformer`.
4. استخدام `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` لمعالجة التواء الأسعار (`Skewness = 4.88` -> `-0.01`).
5. اختيار النموذج الأفضل بناءً على **`CV_R2_Mean`** على بيانات التدريب فقط.

---

## 4. مقارنة الخوارزميات الـ 9 (`model_comparison.csv`)

| الخوارزمية (Model) | CV R² (5-Fold) | Train R² | Test R² | Test Log R² | Test MAE (EGP) | Test RMSE (EGP) | MdAPE % |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ensemble (XGB + HistGBM + Poly2 Ridge)** | **0.8141** | 0.8936 | **0.8024** | **0.9024** | **143,822** | **392,268** | **11.93%** |
| **Poly(2) + Ridge (L2)** | 0.8132 | 0.8874 | 0.7876 | 0.8962 | 144,470 | 406,626 | 12.09% |
| **Gradient Boosting (XGBoost)** | 0.7850 | 0.8815 | 0.7874 | 0.8940 | 153,412 | 406,853 | 12.44% |
| **Random Forest** | 0.7958 | 0.8852 | 0.7832 | 0.8936 | 152,430 | 410,892 | 12.20% |
| **Extra Trees** | 0.7941 | 0.9049 | 0.7789 | 0.8954 | 150,966 | 414,924 | 11.99% |
| **Gradient Boosting (HistGBM)** | 0.7862 | 0.8552 | 0.7783 | 0.8963 | 152,345 | 415,454 | 12.23% |
| **Decision Tree** | 0.7273 | 0.8441 | 0.7403 | 0.8646 | 175,591 | 449,644 | 13.77% |
| **ElasticNet (L1 + L2)** | 0.7653 | 0.7868 | 0.7311 | 0.8761 | 165,208 | 457,546 | 13.62% |
| **Lasso (L1)** | 0.7596 | 0.7758 | 0.7230 | 0.8732 | 168,117 | 464,426 | 13.91% |

---

## 5. هيكل الملفات والمجلدات

```text
├── index.html                     # واجهة الموقع التفاعلية (تعمل على Flask وGitHub Pages مباشرة)
├── .nojekyll                      # ملف تفعيل العرض المباشر للملفات الساكنة على GitHub Pages
├── web_app.py                     # خادم Flask والـ REST API (/api/metadata, /api/predict, /api/gallery)
├── static/
│   ├── css/style.css              # تصميم الواجهة الداكن المتجاوب
│   ├── js/app.js                  # منطق التفاعل + دعم التشغيل الساكن والـ API التلقائي
│   └── data/                      # بيانات JSON وأوزان النموذج للتشغيل المباشر على GitHub Pages
├── car_price_regression.ipynb     # نوتبوك تفاعلي مبسّط ومنفّذ بالكامل (EDA + Regularisation + 9 Models)
├── features.py                    # وحدة هندسة الخصائص الموحدة والتحقق من المدخلات
├── clean_data.py                  # سكريبت تنظيف البيانات الخام
├── train_models.py                # تدريب ومقارنة الخوارزميات وحفظ أفضل نموذج
├── predict.py                     # التوقع عبر سطر الأوامر (CLI) أو الاستيراد البرمجي
├── generate_plots.py              # توليد الرسومات البيانية في مجلد plots/
├── hatla2ee_cleaned.csv           # البيانات النظيفة النهائية (20,436 سيارة)
├── model_comparison.csv           # جدول مقارنة أداء الخوارزميات
├── best_car_price_model.joblib    # حزمة الـ Pipeline النهائي للنموذج الفائز
├── plots/                         # الرسومات البيانية (4 ملفات PNG)
├── tests/test_pipeline.py         # اختبارات الوحدات وتكامل Flask API
├── requirements.txt               # اعتماديات التشغيل والنشر للموقع
├── requirements-dev.txt           # اعتماديات النوتبوك وتوليد الرسومات محلياً
└── run_final.bat                  # تشغيل تلقائي للموقع على ويندوز
```

---

## 6. طريقة التشغيل محلياً

### تشغيل الموقع بضغطة واحدة (Windows)
اضغط مرتين على `run_final.bat` أو نفّذ من الـ Terminal:
```bash
python -m pip install -r requirements.txt
python web_app.py --host 127.0.0.1 --port 5000
```
ثم افتح الرابط: `http://127.0.0.1:5000`

### تشغيل النوتبوك وتوليد الرسومات (اختياري للتطوير)
```bash
python -m pip install -r requirements-dev.txt
python train_models.py
python generate_plots.py
```
ثم افتح `car_price_regression.ipynb` عبر VS Code أو Jupyter.

### التوقع عبر سطر الأوامر (CLI)
```bash
# تشغيل أمثلة جاهزة
python predict.py

# توقع سيارة محددة
python predict.py --make Kia --model Sportage --year 2021 --mileage 70000 --city Giza --color Black --auto 1
```

### تشغيل الاختبارات الآلية
```bash
python -m unittest discover -s tests -v
```

---

## 7. واجهة برمجة التطبيقات (REST API)

- **`GET /api/metadata`**: يرجع إحصائيات البيانات النظيفة، قوائم الماركات والموديلات المترابطة، المدن، الألوان، ومقارنة النماذج.
- **`GET /api/gallery`**: يرجع دليل أشهر `150` موديلاً مصنفة بالفئة مع نطاق السنوات والوسيط السعري وعدد الإعلانات.
- **`POST /api/predict`**: يستقبل JSON بمواصفات السيارة (`make`, `model`, `year`, `mileage_km`, `city`, `color`, `automatic`, `ac`, `power_steering`, `remote_control`) ويرجع السعر التقديري المتوقع، النطاق العادل (`±12%`)، الفئة، ومتوسط السوق الحقيقي.
