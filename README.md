# 🥗 Food & Nutrition Analyser

**An AI-ready analytics engine that validates food-composition data, engineers nutrition features, and serves them through an interactive dashboard.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-Validation-E92063)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)

> Final-year capstone project · Department of Computer Science & Data Engineering · 2026

---

## 📌 Overview

Nutrition datasets are messy. Reported calories often disagree with the macronutrients behind them, values go missing, and portion sizes are not comparable. Models and dashboards built on that data inherit all of those problems.

**Food & Nutrition Analyser** is an end-to-end data engineering project that cleans this up in layers, using a **Medallion architecture** (Bronze → Silver → Gold):

1. **Bronze:** ingest raw records (1,200 synthetic food items across 8 categories, ~8% missingness per nutrient field).
2. **Silver:** validate every record with **Pydantic** schema contracts and a thermodynamic **Atwater 4-4-9** energy check. Invalid records are quarantined and logged.
3. **Gold:** impute missing macros with **category-specific medians** and engineer ML-ready features with custom **scikit-learn** transformers.
4. **Serve:** explore the results in a **Streamlit + Plotly** dashboard and export the feature store as CSV.

Every pipeline run is tracked in **MLflow** (dataset sizes, quarantine counts, per-category metrics).

> **Note on data:** the dataset is synthetic. It is generated in `pipeline.py` from realistic per-category nutrient distributions so the project runs with no external downloads.

---

## ✨ Key Features

| Feature | What it does |
|---|---|
| 🏛️ **Medallion lakehouse** | Raw → validated → feature-engineered Parquet layers under `data/` |
| 🧪 **Schema validation** | Pydantic `FoodItemSchema` enforces types and physical bounds (serving > 0, calories ≤ 1000, macros ≤ 100 g) |
| ⚛️ **Atwater energy check** | Flags records whose reported calories deviate from `4·P + 4·C + 9·F` by more than 30% (or 30 kcal) |
| 🧮 **Category-aware imputation** | `MacroImputer` fills gaps with the median of the same food category, not a global mean |
| 🛠️ **Feature engineering** | `NutritionFeatureEngineer` adds protein-to-calorie ratio, caloric density, calorie tier and carb-to-fiber ratio |
| 📈 **MLflow tracking** | Logs params and metrics for each run to a local `mlflow.db` |
| 📊 **Interactive dashboard** | 4 tabs: scatter, box, stacked bar, radar charts, a sortable explorer and a CSV download |

---

## 🏗️ Architecture

![Workflow diagram](<img width="1568" height="408" alt="workflow_diagram" src="https://github.com/user-attachments/assets/25460b79-f803-4bad-bc05-13f072d85b70" />
)

| Layer | Path | Rows | Responsibility |
|---|---|---|---|
| Bronze | `data/raw/bronze_nutrition.parquet` | 1,200 | Raw synthetic records with simulated missing values |
| Silver | `data/validated/silver_nutrition.parquet` | 1,175 | Records that passed Pydantic and Atwater checks (25 quarantined; 465 missing values remain) |
| Gold | `data/gold/gold_nutrition_ml_ready.parquet` | 1,175 | Imputed + engineered features (13 columns, no missing values) |


### The Atwater check

The gross energy of food is estimated with the Atwater general factor system:

```
Theoretical kcal = 4 × Protein_g + 4 × Carbohydrates_g + 9 × Fat_g
```

A record is quarantined when `|theoretical − reported| > max(30, 0.3 × reported)`.

### Engineered features

| Feature | Formula | Meaning |
|---|---|---|
| `protein_to_calorie_ratio` | `protein_g / max(calories, 1) × 100` | Grams of protein per 100 kcal |
| `caloric_density_100g` | `calories / serving_size_g × 100` | kcal per 100 g, normalised across portion sizes |
| `calorie_category` | bins on caloric density | Low (≤100) · Moderate (101–250) · High (251–400) · Calorie Dense (>400) |
| `carb_to_fiber_ratio` | `carbohydrates_g / max(fiber_g, 0.5)` | Lower values indicate more fiber-rich carbohydrates |

---

## 📊 Results

| Category | Clean records | Mean protein (g / 100 kcal) |
|---|---:|---:|
| Seafood | 154 | 16.49 |
| Poultry & Meat | 126 | 13.74 |
| Dairy & Eggs | 147 | 7.73 |
| Vegetables | 167 | 7.20 |
| Legumes & Nuts | 156 | 4.18 |
| Grains & Cereals | 129 | 2.87 |
| Fruits | 143 | 1.54 |
| Snacks & Sweets | 153 | 0.81 |

---

## 🖥️ Dashboard

| Tab | Contents |
|---|---|
| **📊 Macro Distribution & Ratios** | 4 KPI cards and a scatter of protein efficiency vs. caloric density (point size = serving size) |
| **⚖️ Category Comparative Analysis** | Box plots, stacked calorie-tier bars and a radar chart of average macros |
| **🔎 Food Explorer** | Sortable table ranked by protein efficiency |
| **💾 ML-Ready Feature Store** | Preview of the Gold dataset and a CSV download button |

Sidebar filters for food category and calorie tier update every tab.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or newer
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/food-nutrition-analyser.git
cd food-nutrition-analyser

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
.\venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
# Build the Bronze → Silver → Gold layers and log the run to MLflow
python pipeline.py

# Launch the dashboard
streamlit run app.py

# (Optional) Browse tracked experiments
mlflow ui
```

> The dashboard runs the pipeline automatically on first launch if the Gold file is missing.
> Streamlit opens at `http://localhost:8501` and the MLflow UI at `http://localhost:5000`.

---

## 📁 Project Structure

```
food-nutrition-analyser/
├── app.py               # Streamlit dashboard
├── pipeline.py          # Medallion ETL + MLflow orchestration
├── validation.py        # Pydantic schema + Atwater check
├── transformers.py      # MacroImputer, NutritionFeatureEngineer
├── requirements.txt
├── docs/                # Report, workflow, structure, screenshots
└── data/                # Generated: raw/ validated/ gold/
```

## 🖼️ Code Screenshots

| | |
|---|---|
| [`app.py`](<img width="2400" height="6290" alt="app_py" src="https://github.com/user-attachments/assets/93f861f1-2a73-4e2e-9de0-9a236d109918" />) | Streamlit dashboard |
| [`pipeline.py`](<img width="2298" height="4598" alt="pipeline_py" src="https://github.com/user-attachments/assets/9a066db2-af68-43a5-b8a4-8fef14464154" />) | ETL and MLflow orchestration |
| [`validation.py`](<img width="2232" height="2734" alt="validation_py" src="https://github.com/user-attachments/assets/d476cf1c-e09d-41d9-8631-a0dda8a5c79f" />) | Pydantic and Atwater validation |
| [`transformers.py`](<img width="2096" height="3036" alt="transformers_py" src="https://github.com/user-attachments/assets/f898949c-c3b4-4885-bd66-16a74acdf92c" />) | Custom scikit-learn transformers |
| [`requirements.txt`](<img width="714" height="608" alt="requirements_txt" src="https://github.com/user-attachments/assets/1e698e26-de3f-46f6-ac63-ccfaba34625f" />) | Dependencies |

---

## 🧰 Tech Stack

| Tool | Role |
|---|---|
| **pandas / NumPy** | Data manipulation and numeric computation |
| **PyArrow** | Parquet storage for the lakehouse layers |
| **Pydantic** | Schema contracts and boundary validation |
| **scikit-learn** | `Pipeline`, `BaseEstimator` and `TransformerMixin` |
| **MLflow** | Experiment tracking |
| **Streamlit** | Web app framework |
| **Plotly** | Interactive charts |

---

## 📖 Data Dictionary (Gold layer)

| Column | Type | Notes |
|---|---|---|
| `food_id` | string | Unique ID, e.g. `FOOD_00000` |
| `food_name` | string | Descriptive label |
| `category` | categorical | One of 8 food categories |
| `serving_size_g` | float | Serving weight in grams (> 0) |
| `calories` | float | kcal per serving (0–1000) |
| `protein_g`, `carbohydrates_g`, `fat_g`, `fiber_g` | float | Grams per serving (0–100) |
| `protein_to_calorie_ratio` | float | *Engineered* |
| `caloric_density_100g` | float | *Engineered* |
| `calorie_category` | categorical | *Engineered*, 4 tiers |
| `carb_to_fiber_ratio` | float | *Engineered* |

---

## ⚠️ Known Limitations

- **Synthetic data.** Results illustrate the pipeline, not real food composition.
- **Injected anomalies.** The generator deliberately corrupts ~3% of records' calories (`anomaly_rate=0.03` in `generate_mock_raw_data`) so the Atwater check has something to catch. In the default run, 25 of 1,200 records are quarantined for this reason. Set `anomaly_rate=0` to disable it.
- **Missing values are kept through validation.** `validation.py` converts `NaN` to `None` before the Pydantic check, so records with missing nutrients pass Silver and are imputed in Gold (465 missing values filled in the default run).
- **Dashboard defaults to the first 4 categories** in the category filter; select the rest in the sidebar.

---

## 🔮 Future Scope

- Live connectors to USDA FoodData Central and Open Food Facts
- Meal-recommendation engine (collaborative filtering and constraint-based optimisation)
- Docker / Kubernetes / Google Cloud Run deployment
- Row-level quarantine report surfaced in the dashboard

---

## 👤 Author

**Advik** · [GitHub](https://github.com/advikpandey07)

