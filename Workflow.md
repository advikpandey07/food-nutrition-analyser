# Workflow

This document walks through what happens when you run the project, from raw data to dashboard.

## Overview

![Workflow diagram](<img width="1568" height="408" alt="workflow_diagram" src="https://github.com/user-attachments/assets/25460b79-f803-4bad-bc05-13f072d85b70" />
)

```mermaid
flowchart LR
    A["1. Bronze<br/>pipeline.py<br/>1,200 rows, ~8% missing"] --> B["2. Silver<br/>validation.py<br/>Pydantic + Atwater 4-4-9<br/>1,175 valid / 25 quarantined"]
    B --> C["3. Gold<br/>transformers.py<br/>MacroImputer + FeatureEngineer<br/>1,175 rows x 13 features"]
    C --> D["4. Dashboard<br/>app.py<br/>Streamlit + Plotly"]
    A -.-> M[("MLflow")]
    B -.-> M
    C -.-> M
```

## Step 1: Bronze (ingestion)

**Code:** `generate_mock_raw_data()` in `pipeline.py`

1. For each of 1,200 items, pick one of 8 food categories at random.
2. Draw protein, carbs, fat and fiber from that category's normal distribution (clipped at 0).
3. Derive calories from the Atwater formula plus small noise.
4. Corrupt the calories of ~3% of records so they violate energy balance (to test Step 2).
5. Blank out each nutrient field with ~8% probability to simulate missing data.
6. Save to `data/raw/bronze_nutrition.parquet`.

**MLflow:** logs `raw_record_count` and `raw_missing_values`.

## Step 2: Silver (validation)

**Code:** `validate_nutrition_records()` in `validation.py`

For each row:

1. **Category check:** must be one of the 8 valid categories.
2. **Schema check:** missing values (`NaN`) are converted to `None` so they pass; `FoodItemSchema` enforces serving size > 0, calories 0–1000 and macros 0–100 g.
3. **Atwater check:** if calories, protein, carbs and fat are all present, compute `4P + 4C + 9F` and compare it with reported calories.
4. **Route the record:** pass → `valid_rows`; fail → `quarantine_errors` with the reason.

Output: `data/validated/silver_nutrition.parquet` (1,175 rows; 465 missing values still present).

**MLflow:** logs `valid_records` and `quarantined_records` (25).

```
row ─▶ category valid? ─▶ schema valid? ─▶ Atwater within tolerance? ─▶ SILVER
          │ no               │ no                │ no
          └──────────────────┴───────────────────┴────────────────────▶ QUARANTINE LOG
```

## Step 3: Gold (preprocessing and features)

**Code:** scikit-learn `Pipeline` in `pipeline.py`, with classes from `transformers.py`

```
Pipeline([
    ("imputer",          MacroImputer()),
    ("feature_engineer", NutritionFeatureEngineer()),
])
```

| Stage | Action |
|---|---|
| `MacroImputer.fit` | Compute per-category medians (and a global fallback) for 5 nutrient columns |
| `MacroImputer.transform` | Fill remaining gaps with the category median |
| `NutritionFeatureEngineer` | Add `protein_to_calorie_ratio`, `caloric_density_100g`, `calorie_category`, `carb_to_fiber_ratio` |

Output: `data/gold/gold_nutrition_ml_ready.parquet` (1,175 rows × 13 columns, no missing values).

**MLflow:** logs `mean_protein_to_cal_ratio` and one `mean_p_ratio_<category>` metric per category.

## Step 4: Presentation

**Code:** `app.py`

1. `load_data()` reads the Gold Parquet (running `run_pipeline()` first if it is missing). The result is cached by Streamlit.
2. The sidebar filters by **food category** and **calorie tier**.
3. The filtered data feeds four tabs:

| Tab | Visuals |
|---|---|
| Macro Distribution & Ratios | KPI cards, scatter plot |
| Category Comparative Analysis | Box plot, stacked bar, radar chart |
| Food Explorer | Sortable table |
| ML-Ready Feature Store | Data preview, CSV download |

## Running the workflow

| Goal | Command |
|---|---|
| Build all data layers and log to MLflow | `python pipeline.py` |
| Launch the dashboard | `streamlit run app.py` |
| Inspect tracked runs | `mlflow ui` |

## Record counts at a glance

| Stage | Rows | Columns |
|---|---:|---:|
| Bronze | 1,200 | 9 |
| Silver | 1,175 | 9 |
| Gold | 1,175 | 13 |
