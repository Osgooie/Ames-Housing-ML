#  Ames Housing Price Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Task-Regression%20%26%20Classification-green" />
  <img src="https://img.shields.io/badge/Dataset-Ames%20Housing-purple" />
</p>

<p align="center">
  <a href="#-english">English</a> • <a href="#-فارسی">فارسی</a>
</p>

---

## 📌 English

### Overview
An end-to-end machine learning project on the **Ames Housing** dataset to predict house sale prices (regression) and categorize them into **Low / Medium / High** price tiers (classification).

### Dataset
- **Source:** Ames Housing dataset (Kaggle)
- **Records:** ~2,900 houses
- **Features:** ~80 (numeric + categorical)
- **Target:** `SalePrice`

### Problem Statement
Predict the sale price of a house given its features (size, quality, location, year, etc.), then bin prices into three classes and evaluate classification models.

### Project Pipeline
1. **Data Loading & Inspection** — shape, dtypes, missing values
2. **EDA** — distribution of `SalePrice` (right-skewed), feature-price relationships
3. **Preprocessing**
   - Drop non-informative columns (`Unnamed: 0`, `Garage cond`, duplicate encodings)
   - Handle missing values
   - Remove extreme outliers (0.5% tails on `Lot Area` & `SalePrice`)
   - `ColumnTransformer` → `StandardScaler` (numeric) + `OneHotEncoder` (categorical)
   - **Log-transform target** `log1p(SalePrice)` to handle skewness
4. **Regression Models** — Dummy, Linear, SGD, RandomForest, GradientBoosting
5. **Classification Models** — LogisticRegression, DecisionTree, KNN, RandomForest
   - Target binned into 3 classes via quantiles (33% / 66%)
6. **Evaluation** — RMSE, MAE, R² (regression) / Accuracy, Precision, Recall, F1 (classification)

### Results — Regression

<!-- FILL: مقادیر واقعی از results_df جایگذاری شود -->
| Model | RMSE | MAE | R² |
|-------|------|-----|-----|
| DummyRegressor | … | … | … |
| LinearRegression | … | … | … |
| SGDRegressor | … | … | … |
| RandomForestRegressor | … | … | … |
| GradientBoostingRegressor | … | … | … |
| **Best (log target)** | … | … | **…** |

### Results — Classification

<!-- FILL: مقادیر واقعی از clf_results_df جایگذاری شود -->
| Model | Accuracy | F1 (macro) |
|-------|----------|------------|
| LogisticRegression | … | … |
| DecisionTreeClassifier | … | … |
| KNeighborsClassifier | … | … |
| RandomForestClassifier | … | … |

### Key Findings
- `SalePrice` is right-skewed → log-transform improved error metrics.
- Ensemble models (RF, GB) clearly outperformed linear models → non-linear relationships dominate.
- Top features: `Overall Qual`, `Gr Liv Area`, `Total Bsmt SF`, `Garage Cars`, `Year Built`.

### How to Run
```bash
git clone https://github.com/<your-username>/ames-housing-ml.git
cd ames-housing-ml
pip install -r requirements.txt
jupyter notebook notebooks/AmesHousing_ML.ipynb
```

### Project Structure
```
ames-housing-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── AmesHousing_ML.ipynb
└── results/
    └── figures/
```

### Future Work
- Try XGBoost / LightGBM
- Hyperparameter tuning with GridSearchCV
- Feature engineering (`Total Bathrooms`, `House Age`, `Total SF`)
- Target Encoding for `Neighborhood`
- Streamlit demo for interactive prediction

---

## 📌 فارسی

### معرفی
یک پروژه‌ی **End-to-End** یادگیری ماشین روی دیتاست **Ames Housing** برای پیش‌بینی قیمت فروش خانه (مسئله‌ی رگرسیون) و دسته‌بندی قیمت‌ها به سه گروه **Low / Medium / High** (مسئله‌ی دسته‌بندی).

### دیتاست
- **منبع:** دیتاست Ames Housing (Kaggle)
- **تعداد رکورد:** حدود ۲,۹۰۰ خانه
- **تعداد ویژگی:** حدود ۸۰ (عددی + categorical)
- **متغیر هدف:** `SalePrice`

### تعریف مسئله
پیش‌بینی قیمت فروش خانه با استفاده از ویژگی‌های آن (اندازه، کیفیت، موقعیت، سال ساخت و...)، سپس دسته‌بندی قیمت‌ها به سه گروه و ارزیابی مدل‌های دسته‌بندی.

### مراحل پروژه
۱. **بارگذاری و بررسی داده** — شکل، نوع ستون‌ها، مقادیر خالی  
۲. **تحلیل اکتشافی (EDA)** — توزیع `SalePrice` (چوله به راست)، رابطه‌ی ویژگی‌ها با قیمت  
۳. **پیش‌پردازش**
   - حذف ستون‌های غیرضروری (`Unnamed: 0`، `Garage cond`، encode‌های تکراری)
   - مدیریت مقادیر خالی
   - حذف outlierهای شدید (۰.۵٪ انتهایی `Lot Area` و `SalePrice`)
   - `ColumnTransformer` → `StandardScaler` (عددی) + `OneHotEncoder` (categorical)
   - **Log-transform روی target** با `log1p(SalePrice)` برای کاهش چولگی
۴. **مدل‌های رگرسیون** — Dummy، Linear، SGD، RandomForest، GradientBoosting  
۵. **مدل‌های دسته‌بندی** — LogisticRegression، DecisionTree، KNN، RandomForest
   - تبدیل قیمت به ۳ دسته با quantile (۳۳٪ / ۶۶٪)
۶. **ارزیابی** — RMSE، MAE، R² (رگرسیون) / Accuracy، Precision، Recall، F1 (دسته‌بندی)

### نتایج — رگرسیون

<!-- FILL: مقادیر واقعی از results_df جایگذاری شود -->
| مدل | RMSE | MAE | R² |
|-----|------|-----|-----|
| DummyRegressor | … | … | … |
| LinearRegression | … | … | … |
| SGDRegressor | … | … | … |
| RandomForestRegressor | … | … | … |
| GradientBoostingRegressor | … | … | … |
| **بهترین مدل (log target)** | … | … | **…** |

### نتایج — دسته‌بندی

<!-- FILL: مقادیر واقعی از clf_results_df جایگذاری شود -->
| مدل | Accuracy | F1 (macro) |
|-----|----------|------------|
| LogisticRegression | … | … |
| DecisionTreeClassifier | … | … |
| KNeighborsClassifier | … | … |
| RandomForestClassifier | … | … |

### یافته‌های کلیدی
- `SalePrice` چوله به راست است → log-transform خطا را کاهش داد.
- مدل‌های Ensemble (RF, GB) به‌وضوح از مدل‌های خطی بهتر بودند → روابط غیرخطی غالب است.
- مهم‌ترین ویژگی‌ها: `Overall Qual`، `Gr Liv Area`، `Total Bsmt SF`، `Garage Cars`، `Year Built`.

### نحوه اجرا
```bash
git clone https://github.com/<your-username>/ames-housing-ml.git
cd ames-housing-ml
pip install -r requirements.txt
jupyter notebook notebooks/AmesHousing_ML.ipynb
```

### ساختار پروژه
```
ames-housing-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── AmesHousing_ML.ipynb
└── results/
    └── figures/
```

### کارهای آینده
- تست XGBoost / LightGBM
- Hyperparameter tuning با GridSearchCV
- Feature engineering (`Total Bathrooms`، `House Age`، `Total SF`)
- Target Encoding برای `Neighborhood`
- دموی Streamlit برای پیش‌بینی تعاملی

---

## 📄 License
MIT