import os
import mlflow
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from validation import validate_nutrition_records, VALID_CATEGORIES
from transformers import MacroImputer, NutritionFeatureEngineer

def generate_mock_raw_data(n_samples: int = 1000, random_seed: int = 42, anomaly_rate: float = 0.03) -> pd.DataFrame:
    """Generates realistic synthetic raw food data with simulated missingness
    and a small share of energy-inconsistent records (to exercise the Atwater check)."""
    np.random.seed(random_seed)
    items = []
    
    macro_priors = {
        "Vegetables": {"cal": (25, 10), "p": (2, 1), "c": (5, 2), "f": (0.3, 0.2), "fib": (3, 1)},
        "Fruits": {"cal": (60, 15), "p": (1, 0.5), "c": (15, 4), "f": (0.2, 0.1), "fib": (3, 1)},
        "Poultry & Meat": {"cal": (200, 40), "p": (26, 5), "c": (0, 0), "f": (10, 4), "fib": (0, 0)},
        "Dairy & Eggs": {"cal": (140, 30), "p": (10, 3), "c": (6, 3), "f": (8, 3), "fib": (0, 0)},
        "Grains & Cereals": {"cal": (280, 50), "p": (8, 2), "c": (55, 10), "f": (3, 1.5), "fib": (5, 2)},
        "Legumes & Nuts": {"cal": (450, 80), "p": (20, 6), "c": (25, 8), "f": (35, 10), "fib": (9, 3)},
        "Snacks & Sweets": {"cal": (480, 60), "p": (4, 2), "c": (65, 8), "f": (22, 6), "fib": (1, 0.5)},
        "Seafood": {"cal": (130, 35), "p": (22, 4), "c": (0, 0), "f": (5, 2), "fib": (0, 0)},
    }

    for i in range(n_samples):
        cat = np.random.choice(VALID_CATEGORIES)
        prior = macro_priors[cat]
        
        # Inject realistic values
        serv_size = float(np.random.choice([30.0, 100.0, 150.0, 240.0]))
        p = max(0.0, np.random.normal(*prior["p"]))
        c = max(0.0, np.random.normal(*prior["c"]))
        f = max(0.0, np.random.normal(*prior["f"]))
        fib = max(0.0, np.random.normal(*prior["fib"]))
        cals = max(10.0, (p * 4.0) + (c * 4.0) + (f * 9.0) + np.random.normal(0, 3))

        # Inject a few thermodynamically impossible records (reported calories far from 4P+4C+9F)
        if np.random.rand() < anomaly_rate:
            cals = min(1000.0, cals * np.random.choice([0.3, 2.5]) + 60.0)

        # Introduce ~8% missingness in nutritional entries
        record = {
            "food_id": f"FOOD_{i:05d}",
            "food_name": f"{cat} Item #{i+1}",
            "category": cat,
            "serving_size_g": serv_size,
            "calories": None if np.random.rand() < 0.08 else round(cals, 1),
            "protein_g": None if np.random.rand() < 0.08 else round(p, 1),
            "carbohydrates_g": None if np.random.rand() < 0.08 else round(c, 1),
            "fat_g": None if np.random.rand() < 0.08 else round(f, 1),
            "fiber_g": None if np.random.rand() < 0.08 else round(fib, 1),
        }
        items.append(record)
        
    return pd.DataFrame(items)


def run_pipeline():
    mlflow.set_experiment("Food_Nutrition_Data_Engineering")

    with mlflow.start_run(run_name="Nutrition_ETL_And_Features"):
        # 1. Bronze Layer: Ingestion
        os.makedirs("data/raw", exist_ok=True)
        os.makedirs("data/validated", exist_ok=True)
        os.makedirs("data/gold", exist_ok=True)

        raw_df = generate_mock_raw_data(n_samples=1200)
        raw_df.to_parquet("data/raw/bronze_nutrition.parquet", index=False)
        mlflow.log_param("raw_record_count", len(raw_df))
        mlflow.log_metric("raw_missing_values", int(raw_df.isna().sum().sum()))

        # 2. Silver Layer: Validation & Atwater Checks
        clean_df, quarantine_logs = validate_nutrition_records(raw_df)
        clean_df.to_parquet("data/validated/silver_nutrition.parquet", index=False)
        mlflow.log_metric("quarantined_records", len(quarantine_logs))
        mlflow.log_metric("valid_records", len(clean_df))

        # 3. Gold Layer: Preprocessing & Feature Pipeline
        pipeline = Pipeline([
            ("imputer", MacroImputer()),
            ("feature_engineer", NutritionFeatureEngineer())
        ])

        gold_df = pipeline.fit_transform(clean_df)
        gold_df.to_parquet("data/gold/gold_nutrition_ml_ready.parquet", index=False)

        # 4. Metric Tracking
        mlflow.log_metric("mean_protein_to_cal_ratio", gold_df["protein_to_calorie_ratio"].mean())
        for category, sub_df in gold_df.groupby("category"):
            # Replace '&' and spaces so MLflow accepts the metric key
            clean_category = category.replace("&", "and").replace(" ", "_").lower()
            mlflow.log_metric(f"mean_p_ratio_{clean_category}", float(sub_df["protein_to_calorie_ratio"].mean()))

        print("Pipeline executed successfully.")
        print(f"Bronze: {len(raw_df)} rows | Silver: {len(clean_df)} rows | Gold: {len(gold_df)} rows.")

if __name__ == "__main__":
    run_pipeline()
    
