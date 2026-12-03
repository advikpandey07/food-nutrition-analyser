import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from typing import Optional, List, Tuple

VALID_CATEGORIES = [
    "Vegetables", "Fruits", "Poultry & Meat", "Dairy & Eggs",
    "Grains & Cereals", "Legumes & Nuts", "Snacks & Sweets", "Seafood"
]

class FoodItemSchema(BaseModel):
    food_id: str
    food_name: str
    category: str
    serving_size_g: float = Field(..., gt=0)
    calories: Optional[float] = Field(None, ge=0, le=1000)
    protein_g: Optional[float] = Field(None, ge=0, le=100)
    carbohydrates_g: Optional[float] = Field(None, ge=0, le=100)
    fat_g: Optional[float] = Field(None, ge=0, le=100)
    fiber_g: Optional[float] = Field(None, ge=0, le=100)

def validate_nutrition_records(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[dict]]:
    """Validates records against Pydantic schema and Atwater energy balance rules."""
    valid_rows = []
    quarantine_errors = []

    for idx, row in df.iterrows():
        try:
            # Check categorical constraint
            if row["category"] not in VALID_CATEGORIES:
                raise ValueError(f"Unknown category: {row['category']}")
            
            # Pydantic validation
            # Missing values arrive from pandas as NaN, which Pydantic's ge/le bounds
            # reject. Convert them to None so missing data is allowed through (it is
            # imputed later in the Gold layer) while out-of-range values still fail.
            item_dict = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            FoodItemSchema(**item_dict)
            
            # Physical Consistency Check: Atwater Energy Check (if macros are present)
            if pd.notnull(row["calories"]) and pd.notnull(row["protein_g"]) and \
               pd.notnull(row["carbohydrates_g"]) and pd.notnull(row["fat_g"]):
                theoretical_cal = (row["protein_g"] * 4.0) + (row["carbohydrates_g"] * 4.0) + (row["fat_g"] * 9.0)
                # Flag extreme discrepancies (> 30% difference)
                if abs(theoretical_cal - row["calories"]) > max(30, row["calories"] * 0.3):
                    quarantine_errors.append({
                        "food_id": row["food_id"],
                        "error": f"Atwater mismatch: reported {row['calories']}, expected ~{theoretical_cal:.1f}"
                    })
                    continue

            valid_rows.append(item_dict)

        except (ValidationError, ValueError) as e:
            quarantine_errors.append({"food_id": row.get("food_id", f"idx_{idx}"), "error": str(e)})

    return pd.DataFrame(valid_rows), quarantine_errors
