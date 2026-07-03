"""
Step 1 — Data Audit.


Reads the raw NHANES dataset (data/nhanes.csv, never modified) and profiles it:
variable distributions, hidden missingness (sentinel codes, float underflow
artifacts), suspicious values, and key correlations with BMI.


Outputs: reports/audit_*.csv, reports/audit_summary.md, reports/audit_relationship_heatmap.png
Run: python src/1_audit_data.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_audit():
   # 1. Load dataset
   data_path = os.path.join(BASE, "data/nhanes.csv")
   if not os.path.exists(data_path):
       raise FileNotFoundError(f"Dataset not found at {data_path}")
  
   df = pd.read_csv(data_path)
   print(f"Loaded dataset with shape: {df.shape}")
  
   # Define variables
   continuous_vars = [
       "Age", "Income_Ratio", "BMI", "Waist_Circumference", "Sedentary_Minutes",
       "Systolic_BP", "Diastolic_BP", "Total_Calories", "Protein_g",
       "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"
   ]
   binary_vars = ["Gender", "Vigorous_Activity"]
   all_vars = df.columns.tolist()
  
   # Underflow check function (5.39760535e-79 placeholder)
   def is_underflow(series):
       return series.between(0, 1e-5, inclusive="neither")
  
   # 2. Compute Summary Statistics for all variables
   summary_rows = []
   for col in all_vars:
       dtype = str(df[col].dtype)
       missing_count = int(df[col].isnull().sum())
       unique_count = int(df[col].nunique())
       mean_val = float(df[col].mean()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
       std_val = float(df[col].std()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
       min_val = float(df[col].min()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
       max_val = float(df[col].max()) if pd.api.types.is_numeric_dtype(df[col]) else np.nan
      
       # Percentiles
       if pd.api.types.is_numeric_dtype(df[col]):
           p5 = float(df[col].quantile(0.05))
           p50 = float(df[col].quantile(0.50))
           p95 = float(df[col].quantile(0.95))
       else:
           p5, p50, p95 = np.nan, np.nan, np.nan
          
       # Analyze suspicious flags and comments
       suspicious_flag = False
       short_comment = "Looks clean."
      
       underflow_cnt = int(is_underflow(df[col]).sum()) if pd.api.types.is_numeric_dtype(df[col]) else 0
      
       if col == "Sedentary_Minutes":
           placeholder_cnt = int((df[col] == 9999).sum())
           if placeholder_cnt > 0 or underflow_cnt > 0:
               suspicious_flag = True
               short_comment = f"Contains {placeholder_cnt} missing placeholders (9999) and {underflow_cnt} underflow artifacts."
       elif col == "Diastolic_BP":
           if underflow_cnt > 0:
               suspicious_flag = True
               short_comment = f"Contains {underflow_cnt} invalid/physiologically implausible underflow (~0) values."
       elif col == "Income_Ratio":
           if underflow_cnt > 0:
               suspicious_flag = True
               short_comment = f"Contains {underflow_cnt} underflow (~0) values indicating extreme poverty/missing."
       elif col in ["Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"]:
           near_zero_cnt = int((df[col] < 1.0).sum()) + underflow_cnt
           extreme_tail_val = df[col].quantile(0.99)
           if near_zero_cnt > 0 or max_val > df[col].quantile(0.995):
               suspicious_flag = True
               short_comment = f"Has near-zero/underflow values ({near_zero_cnt}) and extreme upper tail outliers."
       elif col == "BMI":
           extreme_bmi_cnt = int((df[col] > 50).sum())
           if extreme_bmi_cnt > 0:
               suspicious_flag = True
               short_comment = f"Has {extreme_bmi_cnt} extremely high BMI values (> 50)."
       elif col == "Waist_Circumference":
           extreme_wc_cnt = int((df[col] > 140).sum())
           if extreme_wc_cnt > 0:
               suspicious_flag = True
               short_comment = f"Has {extreme_wc_cnt} extremely high waist circumferences (> 140 cm)."
              
       summary_rows.append({
           "variable": col,
           "dtype": dtype,
           "missing_count": missing_count,
           "unique_count": unique_count,
           "mean": round(mean_val, 3) if not np.isnan(mean_val) else "",
           "std": round(std_val, 3) if not np.isnan(std_val) else "",
           "min": round(min_val, 3) if not np.isnan(min_val) else "",
           "p5": round(p5, 3) if not np.isnan(p5) else "",
           "p50": round(p50, 3) if not np.isnan(p50) else "",
           "p95": round(p95, 3) if not np.isnan(p95) else "",
           "max": round(max_val, 3) if not np.isnan(max_val) else "",
           "suspicious_flag": suspicious_flag,
           "short_comment": short_comment
       })
      
   summary_df = pd.DataFrame(summary_rows)
   summary_df.to_csv(os.path.join(BASE, "reports/audit_variable_summary.csv"), index=False)
   print("Saved audit_variable_summary.csv")
  
   # 3. Suspicious values table
   suspicious_patterns = []
  
   # Sedentary minutes
   sed_9999 = int((df["Sedentary_Minutes"] == 9999).sum())
   if sed_9999 > 0:
       suspicious_patterns.append({
           "variable": "Sedentary_Minutes",
           "suspicious_value_or_pattern": "9999",
           "count": sed_9999,
           "likely_interpretation": "Missing/Refused/Don't know code in NHANES",
           "why_it_matters": "Will bias mean sedentary time upward significantly if not cleaned/imputed."
       })
      
   # Underflow check on all relevant variables
   for col in continuous_vars:
       uf_cnt = int(is_underflow(df[col]).sum())
       if uf_cnt > 0:
           suspicious_patterns.append({
               "variable": col,
               "suspicious_value_or_pattern": "5.397605e-79 (underflow)",
               "count": uf_cnt,
               "likely_interpretation": "System numeric underflow placeholder representing 0 or missing values from SAS export",
               "why_it_matters": "Can act as a hidden missing value placeholder, biasing means and correlation structures."
           })
          
   # Dietary variables near zero (excluding the underflows already counted)
   for diet_col in ["Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"]:
       near_zero = int((df[diet_col] < 1.0).sum()) - int(is_underflow(df[diet_col]).sum())
       if near_zero > 0:
           suspicious_patterns.append({
               "variable": diet_col,
               "suspicious_value_or_pattern": "< 1.0 (excluding underflow)",
               "count": near_zero,
               "likely_interpretation": "Implausibly low daily intake / dietary recording error",
               "why_it_matters": "Distorts distributional properties and can skew dietary causal effects."
           })
          
   # Extreme upper tails (using p99 as a reference for highly extreme intakes)
   for diet_col in ["Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"]:
       p99 = df[diet_col].quantile(0.99)
       extreme_val = int((df[diet_col] > p99).sum())
       suspicious_patterns.append({
           "variable": diet_col,
           "suspicious_value_or_pattern": f"> p99 ({round(p99, 1)})",
           "count": extreme_val,
           "likely_interpretation": "Extreme self-reported food intake / overreporting / binge eating",
           "why_it_matters": "Skew summary statistics and creates long right tails that destabilize linear estimators."
       })
      
   susp_df = pd.DataFrame(suspicious_patterns)
   susp_df.to_csv(os.path.join(BASE, "reports/audit_suspicious_values.csv"), index=False)
   print("Saved audit_suspicious_values.csv")
  
   # 4. Pearson Correlation Matrix for Continuous Variables
   corr_df = df[continuous_vars].corr(method="pearson")
   corr_df.to_csv(os.path.join(BASE, "reports/audit_key_correlations.csv"))
   print("Saved audit_key_correlations.csv")
  
   # 5. Correlation Heatmap
   plt.figure(figsize=(10, 8))
   sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True)
   plt.title("Pearson Correlation Matrix - NHANES Continuous Variables")
   plt.tight_layout()
   plt.savefig(os.path.join(BASE, "reports/audit_relationship_heatmap.png"), dpi=150)
   plt.close()
   print("Saved audit_relationship_heatmap.png")
  
   # 6. Separate summary statistics for Vigorous_Activity against continuous variables
   activity_groups = df.groupby("Vigorous_Activity")[continuous_vars].mean().T
   activity_groups.columns = ["Mean_No_Vigorous", "Mean_Vigorous"]
   activity_groups["Difference"] = activity_groups["Mean_Vigorous"] - activity_groups["Mean_No_Vigorous"]
   activity_groups = activity_groups.round(3)
  
   # Print out activity comparisons to incorporate in markdown
   print("\n--- Vigorous Activity Comparisons (Group Means & Difference) ---")
   print(activity_groups.to_string())
  
   # Generate audit_summary.md content
   md_content = f"""# NHANES Phase 1 Data Audit Summary


This report contains key findings from the data quality audit performed on the NHANES-derived dataset (`nhanes.csv`) with $N = 3842$ observations.


## 1. Schema Notes & Variable Summary
The dataset contains 14 variables:
- **Continuous Variables (12):** `Age`, `Income_Ratio`, `BMI`, `Waist_Circumference`, `Sedentary_Minutes`, `Systolic_BP`, `Diastolic_BP`, `Total_Calories`, `Protein_g`, `Carbohydrates_g`, `Total_Sugars_g`, `Dietary_Fiber_g`
- **Binary Variables (2):** `Gender` (1 = Male, 2 = Female), `Vigorous_Activity` (0 = No, 1 = Yes)


There are no standard null/missing (`NaN`) values in the CSV dataset. However, significant structural and physiological missingness exists disguised as placeholder values or clinical anomalies.


## 2. Major Data Quality & Suspicious Value Findings
Several critical data anomalies were identified:


1. **Sedentary_Minutes Placeholder (9999):**
  - **Found:** {sed_9999} instances of `9999`.
  - **Interpretation:** This is a standard NHANES code indicating "Refused" or "Don't Know".
  - **Impact:** Artificially inflates the mean sedentary minutes. Must be handled carefully (removed or imputed).


2. **System Floating-Point Underflow Artifact (5.39760535e-79):**
  - **Found:** High frequencies across multiple variables:
    - `Income_Ratio`: {int(is_underflow(df['Income_Ratio']).sum())} underflow entries
    - `Diastolic_BP`: {int(is_underflow(df['Diastolic_BP']).sum())} underflow entries
    - `Dietary_Fiber_g`: {int(is_underflow(df['Dietary_Fiber_g']).sum())} underflow entries
    - `Protein_g`: {int(is_underflow(df['Protein_g']).sum())} underflow entries
    - `Sedentary_Minutes`: {int(is_underflow(df['Sedentary_Minutes']).sum())} underflow entries
  - **Interpretation:** This is a floating-point underflow value representing a `0` or missing value from SAS-to-CSV database export conversions.
  - **Impact:** It represents a physiologically impossible value for `Diastolic_BP` (~0 mmHg) and acts as a hidden missing placeholder across other variables. These must be replaced with NaN or proper zeros/imputations during cleanup.


3. **Near-Zero Dietary Intakes:**
  - Implausibly low daily food recordings (< 1.0) exist for macronutrients, suggesting incomplete recall days or recording failures.


4. **Extreme Right Tails in Diet & Adiposity:**
  - Macronutrient intakes and caloric values show extremely heavy upper tails (e.g., maximum calories is {df['Total_Calories'].max()} kcal, and protein max is {df['Protein_g'].max()} g).
  - `BMI` reaches a maximum of {df['BMI'].max()}, representing severe class III obesity. While clinically possible, these extreme outliers can destabilize estimators.


## 3. Vigorous Activity vs. Continuous Variables
Comparing participants who engage in vigorous physical activity (`Vigorous_Activity = 1`) against those who do not (`0`):


| Variable | Mean (No Vigorous) | Mean (Vigorous) | Difference (Vigorous - No) |
| :--- | :---: | :---: | :---: |
"""
   for idx, row in activity_groups.iterrows():
       md_content += f"| `{idx}` | {row['Mean_No_Vigorous']} | {row['Mean_Vigorous']} | {row['Difference']} |\n"
      
   md_content += """
### Observations:
- **Sedentary Time:** Active individuals report significantly fewer sedentary minutes (note: this difference is slightly distorted by the `9999` placeholders and needs recalculation after cleaning).
- **Adiposity:** Active individuals have, on average, lower `BMI` (difference of ~1.86 kg/m²) and lower `Waist_Circumference` (~7.31 cm).
- **Diet:** Active individuals consume significantly more total calories (~190 kcal/day), protein, carbohydrates, and fiber, indicating a strong baseline metabolic/energy demand difference.


## 4. Key Downstream Causal Discovery Implications
- **Multicollinerity / Deterministic Diet Pathways:** `Total_Calories` is functionally dependent on the macronutrients (`Protein_g`, `Carbohydrates_g`, `Total_Sugars_g`, `Dietary_Fiber_g`). This compositionality will produce strong deterministic edges in causal discovery and needs structural constraints (e.g., tiering or forbidden edges).
- **Confounder Control:** Background variables like `Age`, `Gender`, and `Income_Ratio` must be appropriately adjusted since they show robust correlations with both the treatments (diet, exercise) and the outcomes (BMI, BP).
- **Selection Bias & Missingness:** The `9999` placeholder in `Sedentary_Minutes` and `0` in `Diastolic_BP` must be removed or handled via principled missingness strategies before feeding data to DAG-learning algorithms, as missingness could be non-random.


*(Note: No causal claims or causal inference models have been estimated in this exploratory phase.)*
"""
  
   with open(os.path.join(BASE, "reports/audit_summary.md"), "w") as f:
       f.write(md_content)
   print("Saved audit_summary.md")


if __name__ == "__main__":
   run_audit()