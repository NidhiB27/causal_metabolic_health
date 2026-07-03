"""
Step 2 — Data Cleaning.


Applies minimal, logged cleaning rules to the raw data: sentinel codes (9999)
and floating-point underflow artifacts are recoded to NaN with flag columns.
Nothing is imputed and no rows are dropped. A parallel winsorized "sensitivity"
dataset is produced to test robustness against extreme tails.


Outputs: data/cleaned/cleaned_primary.csv, data/cleaned/cleaned_sensitivity.csv,
        reports/cleaning_*.csv, reports/cleaning_summary.md
Run: python src/2_clean_data.py (requires Step 1)
"""
import os
import pandas as pd
import numpy as np


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean_data():
   raw_path = os.path.join(BASE, "data/nhanes.csv")
   if not os.path.exists(raw_path):
       raise FileNotFoundError(f"Raw dataset not found at {raw_path}")
      
   df_raw = pd.read_csv(raw_path)
  
   # Task A: Validate Expected Columns
   expected_cols = [
       "Age", "Gender", "Income_Ratio", "BMI", "Waist_Circumference",
       "Vigorous_Activity", "Sedentary_Minutes", "Systolic_BP", "Diastolic_BP",
       "Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"
   ]
   missing_cols = [col for col in expected_cols if col not in df_raw.columns]
   if missing_cols:
       raise ValueError(f"Missing expected columns: {missing_cols}")
      
   n_rows_raw, n_cols_raw = df_raw.shape
   total_missing_raw = int(df_raw.isnull().sum().sum())
  
   # Task B: Create primary cleaned dataset
   df_primary = df_raw.copy()
  
   # Rule 1: Sedentary minutes sentinel code (9999)
   original_sedentary = df_raw["Sedentary_Minutes"].copy()
   df_primary["flag_sedentary_9999"] = (original_sedentary == 9999).astype(int)
   df_primary.loc[df_primary["Sedentary_Minutes"] == 9999, "Sedentary_Minutes"] = np.nan
   sed_9999_cnt = int(df_primary["flag_sedentary_9999"].sum())
  
   # Rule 2: Impossible diastolic blood pressure values (0)
   original_diastolic = df_raw["Diastolic_BP"].copy()
   df_primary["flag_diastolic_zero"] = (original_diastolic == 0).astype(int)
   df_primary.loc[df_primary["Diastolic_BP"] == 0, "Diastolic_BP"] = np.nan
   diastolic_zero_cnt = int(df_primary["flag_diastolic_zero"].sum())
  
   # Rule 3: Near-zero floating underflow artifacts (0 < value < 1e-12)
   underflow_vars = ["Income_Ratio", "Sedentary_Minutes", "Diastolic_BP", "Protein_g", "Dietary_Fiber_g"]
   underflow_flags = {
       "Income_Ratio": "flag_income_ratio_underflow",
       "Sedentary_Minutes": "flag_sedentary_underflow",
       "Diastolic_BP": "flag_diastolic_underflow",
       "Protein_g": "flag_protein_underflow",
       "Dietary_Fiber_g": "flag_dietary_fiber_underflow"
   }
  
   underflow_counts = {}
   for var in underflow_vars:
       original_var = df_raw[var].copy()
       # Determine underflow condition on original data
       is_uf = (original_var > 0) & (original_var < 1e-12)
       df_primary[underflow_flags[var]] = is_uf.astype(int)
       df_primary.loc[is_uf, var] = np.nan
       underflow_counts[var] = int(is_uf.sum())
      
   n_rows_primary, n_cols_primary = df_primary.shape
   total_missing_primary = int(df_primary[expected_cols].isnull().sum().sum())
  
   # Save Primary Cleaned Dataset
   df_primary.to_csv(os.path.join(BASE, "data/cleaned/cleaned_primary.csv"), index=False)
   print("Saved cleaned_primary.csv")
  
   # Task C: Create sensitivity cleaned dataset
   df_sensitivity = df_primary.copy()
  
   # Rule 8: Conservative winsorization
   winsor_vars = [
       "BMI", "Waist_Circumference", "Total_Calories", "Protein_g",
       "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g", "Sedentary_Minutes"
   ]
  
   winsor_bounds = {}
   winsor_affected_counts = {}
  
   for var in winsor_vars:
       series = df_primary[var]
       lower_bound = float(series.quantile(0.01))
       upper_bound = float(series.quantile(0.99))
      
       winsorized = series.clip(lower_bound, upper_bound)
      
       # Count how many non-null rows actually changed
       affected_mask = (series.notnull()) & (series != winsorized)
       affected_cnt = int(affected_mask.sum())
      
       df_sensitivity[var] = winsorized
       winsor_bounds[var] = (lower_bound, upper_bound)
       winsor_affected_counts[var] = affected_cnt
      
   n_rows_sensitivity, n_cols_sensitivity = df_sensitivity.shape
   total_missing_sensitivity = int(df_sensitivity[expected_cols].isnull().sum().sum())
  
   # Save Sensitivity Cleaned Dataset
   df_sensitivity.to_csv(os.path.join(BASE, "data/cleaned/cleaned_sensitivity.csv"), index=False)
   print("Saved cleaned_sensitivity.csv")
  
   # Task D: Create cleaning log
   log_rows = []
  
   # 1. Sedentary 9999 recode
   log_rows.append({
       "variable": "Sedentary_Minutes",
       "issue_type": "Sentinel Code",
       "detection_rule": "value == 9999",
       "action_taken": "Recoded to NaN, flag_sedentary_9999 created",
       "affected_rows": sed_9999_cnt,
       "dataset_version": "primary",
       "lower_winsor_bound": "",
       "upper_winsor_bound": ""
   })
  
   # 2. Diastolic 0 recode
   log_rows.append({
       "variable": "Diastolic_BP",
       "issue_type": "Impossible Value",
       "detection_rule": "value == 0",
       "action_taken": "Recoded to NaN, flag_diastolic_zero created",
       "affected_rows": diastolic_zero_cnt,
       "dataset_version": "primary",
       "lower_winsor_bound": "",
       "upper_winsor_bound": ""
   })
  
   # 3. Underflows
   for var in underflow_vars:
       log_rows.append({
           "variable": var,
           "issue_type": "Floating Underflow",
           "detection_rule": "value > 0 AND value < 1e-12",
           "action_taken": f"Recoded to NaN, {underflow_flags[var]} created",
           "affected_rows": underflow_counts[var],
           "dataset_version": "primary",
           "lower_winsor_bound": "",
           "upper_winsor_bound": ""
       })
      
   # 4. Winsorized variables
   for var in winsor_vars:
       lb, ub = winsor_bounds[var]
       log_rows.append({
           "variable": var,
           "issue_type": "Outliers",
           "detection_rule": f"value < 1st percentile ({round(lb, 4)}) OR value > 99th percentile ({round(ub, 4)})",
           "action_taken": "Winsorized (clipped) to 1st and 99th percentiles",
           "affected_rows": winsor_affected_counts[var],
           "dataset_version": "sensitivity",
           "lower_winsor_bound": lb,
           "upper_winsor_bound": ub
       })
      
   df_log = pd.DataFrame(log_rows)
   df_log.to_csv(os.path.join(BASE, "reports/cleaning_rules_applied.csv"), index=False)
   print("Saved cleaning_rules_applied.csv")
  
   # Task E: Before/After Summary
   summary_rows = [
       {
           "dataset_version": "raw",
           "n_rows": n_rows_raw,
           "n_columns": n_cols_raw,
           "total_missing_values": total_missing_raw,
           "notes": "original uploaded dataset"
       },
       {
           "dataset_version": "primary",
           "n_rows": n_rows_primary,
           "n_columns": n_cols_primary,
           "total_missing_values": total_missing_primary,
           "notes": "sentinel/impossible/underflow values recoded to missing plus flags added"
       },
       {
           "dataset_version": "sensitivity",
           "n_rows": n_rows_sensitivity,
           "n_columns": n_cols_sensitivity,
           "total_missing_values": total_missing_sensitivity,
           "notes": "primary dataset plus 1st/99th percentile winsorization on selected variables"
       }
   ]
   df_summary = pd.DataFrame(summary_rows)
   df_summary.to_csv(os.path.join(BASE, "reports/before_after_cleaning_summary.csv"), index=False)
   print("Saved before_after_cleaning_summary.csv")
  
   # Task F: Create markdown summary
   md_content = f"""# Cleaning Summary


## Primary Dataset Actions
The following systematic cleaning rules were applied to the raw NHANES dataset to produce the primary cleaned dataset:


1. **Sedentary Minutes Sentinel Recoding (Rule 1)**:
  - **Detection Rule**: `Sedentary_Minutes == 9999`
  - **Action**: Recoded these placeholder values to `NaN`.
  - **Flag Created**: `flag_sedentary_9999` (1 if affected, 0 otherwise).
  - **Affected Rows**: {sed_9999_cnt} rows.


2. **Physiologically Impossible Diastolic Blood Pressure Recoding (Rule 2)**:
  - **Detection Rule**: `Diastolic_BP == 0`
  - **Action**: Recoded these impossible values to `NaN`.
  - **Flag Created**: `flag_diastolic_zero` (1 if affected, 0 otherwise).
  - **Affected Rows**: {diastolic_zero_cnt} rows.


3. **Near-Zero Floating Underflow Artifacts Recoding (Rule 3)**:
  - **Detection Rule**: `value > 0 AND value < 1e-12` (targeting SAS-to-CSV `5.39760535e-79` conversion placeholders).
  - **Action**: Recoded small positive underflows to `NaN` for selected columns and added indicators.
  - **Variables Affected & Counts**:
    - `Income_Ratio`: {underflow_counts['Income_Ratio']} affected rows (flag: `flag_income_ratio_underflow`)
    - `Sedentary_Minutes`: {underflow_counts['Sedentary_Minutes']} affected rows (flag: `flag_sedentary_underflow`)
    - `Diastolic_BP`: {underflow_counts['Diastolic_BP']} affected rows (flag: `flag_diastolic_underflow`)
    - `Protein_g`: {underflow_counts['Protein_g']} affected rows (flag: `flag_protein_underflow`)
    - `Dietary_Fiber_g`: {underflow_counts['Dietary_Fiber_g']} affected rows (flag: `flag_dietary_fiber_underflow`)


No other variables had underflow rules applied, and no extreme values were capped or removed. Gender and Vigorous Activity columns were kept entirely in their raw state.


## Sensitivity Dataset Actions
A second dataset was generated using conservative winsorization at the **1st and 99th percentiles** applied to select continuous variables from the primary cleaned dataset:
- **Variables Winsorized**: `BMI`, `Waist_Circumference`, `Total_Calories`, `Protein_g`, `Carbohydrates_g`, `Total_Sugars_g`, `Dietary_Fiber_g`, `Sedentary_Minutes`.
- **Capping Process**: Values below the 1st percentile were set to the 1st percentile, and values above the 99th percentile were set to the 99th percentile. Capping was done *after* Rule 1-3 recoding so that `NaN` values were correctly ignored and left as `NaN`.
- **Winsorization Bounds and Affected Rows**:
"""
   for var in winsor_vars:
       lb, ub = winsor_bounds[var]
       md_content += f"  - `{var}`: Lower bound = {round(lb, 4)}, Upper bound = {round(ub, 4)} ({winsor_affected_counts[var]} values changed)\n"
      
   md_content += """
Variables like `Age`, `Gender`, `Income_Ratio`, `Vigorous_Activity`, `Systolic_BP`, and `Diastolic_BP` were strictly excluded from winsorization.


## Missingness Handling
- Missingness was systematically introduced *only* by recoding known invalid sentinel values (9999), clinically impossible readings (0), and database floating-point underflow artifacts.
- No rows were globally dropped.
- No imputation (mean, median, model-based, or constant) was performed.
- All created missing values remain represented as `NaN` to avoid introducing bias before causal discovery.


## Caveats
- **Plausible Extremes**: All extreme values in the primary dataset (including severe obesity BMI and massive daily caloric intakes) were left completely untouched to preserve natural biological variability.
- **Robustness Only**: The sensitivity dataset is intended strictly for downstream robustness analysis to verify that extreme outliers do not destabilize causal discovery search or regression estimators.
"""
   with open(os.path.join(BASE, "reports/cleaning_summary.md"), "w") as f:
       f.write(md_content)
   print("Saved cleaning_summary.md")


if __name__ == "__main__":
   clean_data()