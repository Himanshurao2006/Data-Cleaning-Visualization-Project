# 🧹📊 Data Cleaning & Visualization — Titanic Dataset

A complete Python data science project covering **data cleaning**, **feature engineering**, and **exploratory data analysis (EDA)** with rich visualizations — built on the classic Titanic dataset.

---

## 🗂️ Project Structure

```
data_cleaning_visualization/
│
├── clean.py            # Data cleaning & feature engineering pipeline
├── visualize.py        # 10 charts + dashboard generator
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── plots/              # Output folder (auto-created)
    ├── 00_dashboard.png
    ├── 01_survival_overview.png
    ├── 02_survival_by_sex.png
    ├── 03_survival_by_class.png
    ├── 04_age_distribution.png
    ├── 05_fare_distribution.png
    ├── 06_correlation_heatmap.png
    ├── 07_age_band_survival.png
    ├── 08_family_size_survival.png
    ├── 09_embarkation_port.png
    └── 10_class_age_boxplot.png
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/data-cleaning-visualization.git
cd data-cleaning-visualization
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Run Cleaning Only

Loads Titanic data, cleans it, and saves `titanic_cleaned.csv`:

```bash
python clean.py
```

### Run Cleaning + All Visualizations

Generates 11 charts (10 individual + 1 dashboard) saved into `plots/`:

```bash
python visualize.py
```

---

## 🧹 Data Cleaning Steps

| Step | Action | Reason |
|---|---|---|
| **Missing Values** | Age → median fill | Robust to skew |
| | Embarked → mode fill | Only 2 missing |
| | Deck → dropped | 77% missing |
| **Duplicates** | Removed exact duplicates | Data integrity |
| **Outliers** | Fare capped via IQR×3 | Preserve distribution shape |
| **Redundant Columns** | Dropped `alive`, `who`, `adult_male`, `embark_town` | Derived/redundant |

### Feature Engineering

| New Feature | Description |
|---|---|
| `family_size` | `sibsp + parch + 1` |
| `is_alone` | 1 if travelling alone, else 0 |
| `age_band` | Child / Teen / Young Adult / Adult / Senior |
| `fare_band` | Low / Mid / High / Very High (quartile bins) |
| `sex_encoded` | Male=1, Female=0 |
| `embarked_encoded` | S=0, C=1, Q=2 |

---

## 📊 Visualizations

| # | Chart | Key Insight |
|---|---|---|
| 00 | **Dashboard** | All key charts in one view |
| 01 | Survival Overview | ~38% of passengers survived |
| 02 | Survival by Sex | Women had ~74% survival vs ~19% for men |
| 03 | Survival by Class | 1st class had the highest survival rate |
| 04 | Age Distribution | Children had better survival odds |
| 05 | Fare Distribution | Right-skewed; most paid low fares |
| 06 | Correlation Heatmap | `pclass` negatively correlated with survival |
| 07 | Survival by Age Band | Children most likely to survive |
| 08 | Family Size | Small families (2-4) survived best |
| 09 | Embarkation Port | 72% boarded at Southampton |
| 10 | Age by Class | Box plots reveal class-age patterns |

---

## 🔧 How It Works

```
Raw Titanic Data (seaborn built-in)
         │
         ▼
   clean.py
   ├── Remove duplicates
   ├── Fill / drop missing values
   ├── Cap fare outliers (IQR method)
   ├── Engineer new features
   └── Encode categorical columns
         │
         ▼
   titanic_cleaned.csv
         │
         ▼
   visualize.py
   └── 10 charts + dashboard → plots/
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plot rendering |
| `seaborn` | Statistical visualizations + dataset |

---

## 💡 Extending the Project

- **Use your own dataset** — Modify `load_titanic()` in `clean.py` to load any CSV.
- **Add ML model** — Import cleaned data into scikit-learn for survival prediction.
- **Export to PDF report** — Use `matplotlib.backends.backend_pdf` to bundle all plots.

---

## 📄 License

Open source under the [MIT License](LICENSE).

---

## 🙋 Author

Built with Python, pandas, matplotlib & seaborn.  
Star ⭐ the repo if you found it useful!
