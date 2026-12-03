import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class MacroImputer(BaseEstimator, TransformerMixin):
    """Imputes missing macros using category medians to maintain realistic macro profiles."""
    def __init__(self, target_cols=None):
        self.target_cols = target_cols or ["calories", "protein_g", "carbohydrates_g", "fat_g", "fiber_g"]
        self.medians_ = {}

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        for col in self.target_cols:
            self.medians_[col] = df.groupby("category")[col].median().to_dict()
            # Fallback to global median if category is entirely NaN
            self.medians_[f"{col}_global"] = df[col].median()
        return self

    def transform(self, X: pd.DataFrame):
        df = X.copy()
        for col in self.target_cols:
            def fill_fn(row):
                if pd.notnull(row[col]):
                    return row[col]
                cat_val = self.medians_[col].get(row["category"], np.nan)
                return cat_val if pd.notnull(cat_val) else self.medians_[f"{col}_global"]
            df[col] = df.apply(fill_fn, axis=1)
        return df


class NutritionFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Computes:
    1. Protein-to-calorie ratio (g/100kcal)
    2. Calorie categories (Low, Moderate, High, Dense)
    3. Nutrient balance metrics
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame):
        df = X.copy()

        # 1. Protein-to-Calorie Ratio (g per 100 kcal)
        # Avoid zero-division by clipping calories to minimum 1.0
        safe_cals = df["calories"].clip(lower=1.0)
        df["protein_to_calorie_ratio"] = (df["protein_g"] / safe_cals) * 100.0

        # 2. Caloric Density per 100g
        df["caloric_density_100g"] = (df["calories"] / df["serving_size_g"]) * 100.0

        # 3. Categorize Calories (Based on USDA kcal per 100g standard thresholds)
        # Low: <= 100 kcal/100g, Moderate: 101-250, High: 251-400, Very High: > 400
        bins = [-np.inf, 100.0, 250.0, 400.0, np.inf]
        labels = ["Low Calorie", "Moderate Calorie", "High Calorie", "Calorie Dense"]
        df["calorie_category"] = pd.cut(df["caloric_density_100g"], bins=bins, labels=labels)

        # 4. Carb to Fiber Ratio (lower is generally better for metabolic health)
        df["carb_to_fiber_ratio"] = df["carbohydrates_g"] / (df["fiber_g"].clip(lower=0.5))

        return df
