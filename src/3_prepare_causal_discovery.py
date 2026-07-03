"""
Step 3 — Prepare Causal Discovery Inputs.


Builds complete-case, analysis-ready datasets (core 11-variable and extended
14-variable versions, from both primary and winsorized data) and encodes the
domain background knowledge: tier ordering (background -> lifestyle/diet ->
adiposity -> physiology) and forbidden edges, including the compositional
constraint that Total_Calories cannot cause its own macronutrient components.


Outputs: data/analysis_ready/*.csv, outputs/discovery/discovery_tier_specification.csv,
        outputs/discovery/discovery_forbidden_edges.csv
Run: python src/3_prepare_causal_discovery.py (requires Step 2)
"""
import os
import pandas as pd
import itertools


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def prepare_discovery():
   # ── Task A: Validate inputs ──
   primary_path = os.path.join(BASE, "data/cleaned/cleaned_primary.csv")
   sensitivity_path = os.path.join(BASE, "data/cleaned/cleaned_sensitivity.csv")
   for p in [primary_path, sensitivity_path]:
       if not os.path.exists(p):
           raise FileNotFoundError(f"Required cleaned dataset not found: {p}")


   df_primary = pd.read_csv(primary_path)
   df_sensitivity = pd.read_csv(sensitivity_path)


   # Variable sets
   core_vars = [
       "Age", "Gender", "Income_Ratio", "Vigorous_Activity", "Sedentary_Minutes",
       "Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g",
       "Dietary_Fiber_g", "BMI"
   ]
   extended_vars = core_vars + ["Waist_Circumference", "Systolic_BP", "Diastolic_BP"]


   for v in extended_vars:
       if v not in df_primary.columns:
           raise ValueError(f"Missing expected column in primary: {v}")
       if v not in df_sensitivity.columns:
           raise ValueError(f"Missing expected column in sensitivity: {v}")


   # Tier definitions
   tiers = {
       "Age": (1, "Background / upstream"),
       "Gender": (1, "Background / upstream"),
       "Income_Ratio": (1, "Background / upstream"),
       "Vigorous_Activity": (2, "Lifestyle and diet"),
       "Sedentary_Minutes": (2, "Lifestyle and diet"),
       "Total_Calories": (2, "Lifestyle and diet"),
       "Protein_g": (2, "Lifestyle and diet"),
       "Carbohydrates_g": (2, "Lifestyle and diet"),
       "Total_Sugars_g": (2, "Lifestyle and diet"),
       "Dietary_Fiber_g": (2, "Lifestyle and diet"),
       "BMI": (3, "Adiposity"),
       "Waist_Circumference": (3, "Adiposity"),
       "Systolic_BP": (4, "Physiology / health-state"),
       "Diastolic_BP": (4, "Physiology / health-state"),
   }


   # ── Create output directories ──
   os.makedirs(os.path.join(BASE, "data/analysis_ready"), exist_ok=True)
   os.makedirs(os.path.join(BASE, "outputs/discovery"), exist_ok=True)


   # ── Tasks B & C: Prepare discovery datasets ──
   summary_rows = []


   def save_discovery_set(df_source, var_list, source_version, var_set_label, name_prefix):
       subset = df_source[var_list].copy()
       subset_path = os.path.join(BASE, f"data/analysis_ready/{name_prefix}.csv")
       subset.to_csv(subset_path, index=False)


       cc = subset.dropna().copy()
       cc_path = os.path.join(BASE, f"data/analysis_ready/{name_prefix}_completecase.csv")
       cc.to_csv(cc_path, index=False)


       dropped = len(subset) - len(cc)
       summary_rows.append({
           "dataset_name": f"{name_prefix}_completecase",
           "source_version": source_version,
           "variable_set": var_set_label,
           "n_rows": len(cc),
           "n_columns": len(var_list),
           "dropped_due_to_missing": dropped,
           "notes": f"Complete-case subset of {name_prefix}"
       })
       print(f"Saved {name_prefix}.csv ({len(subset)} rows) and completecase ({len(cc)} rows, {dropped} dropped)")
       return len(cc)


   # Primary
   save_discovery_set(df_primary, core_vars, "primary", "core", "discovery_core_primary")
   save_discovery_set(df_primary, extended_vars, "primary", "extended", "discovery_extended_primary")
   # Sensitivity
   save_discovery_set(df_sensitivity, core_vars, "sensitivity", "core", "discovery_core_sensitivity")
   save_discovery_set(df_sensitivity, extended_vars, "sensitivity", "extended", "discovery_extended_sensitivity")


   # ── Task D: Discovery dataset summary ──
   pd.DataFrame(summary_rows).to_csv(
       os.path.join(BASE, "outputs/discovery/discovery_dataset_summary.csv"), index=False
   )
   print("Saved discovery_dataset_summary.csv")


   # ── Task E: Tier specification ──
   tier_rows = [
       {"variable": v, "tier": t[0], "tier_label": t[1]}
       for v, t in tiers.items()
   ]
   pd.DataFrame(tier_rows).to_csv(
       os.path.join(BASE, "outputs/discovery/discovery_tier_specification.csv"), index=False
   )
   print("Saved discovery_tier_specification.csv")


   # ── Forbidden edges ──
   forbidden = []
   all_vars = list(tiers.keys())
   tier1_vars = ["Age", "Gender", "Income_Ratio"]


   # Rule: no incoming edges into Tier 1 variables
   for target in tier1_vars:
       for source in all_vars:
           if source != target:
               forbidden.append({
                   "source_variable": source,
                   "target_variable": target,
                   "forbidden_reason": f"No incoming edges allowed into {target} (exogenous background variable)"
               })


   # Rule: reverse cross-tier edges forbidden
   for source in all_vars:
       s_tier = tiers[source][0]
       for target in all_vars:
           if source == target:
               continue
           t_tier = tiers[target][0]
           if s_tier > t_tier:
               # Check not already captured by the tier1 rule
               if target not in tier1_vars:
                   forbidden.append({
                       "source_variable": source,
                       "target_variable": target,
                       "forbidden_reason": f"Reverse cross-tier edge forbidden: Tier {s_tier} -> Tier {t_tier}"
                   })


   # Rule: compositional: Total_Calories functionally determined by macronutrients,
   # so forbid Total_Calories -> X for X in {Protein_g, Carbohydrates_g, Total_Sugars_g, Dietary_Fiber_g}
   macro_vars = ["Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"]
   for macro in macro_vars:
       forbidden.append({
           "source_variable": "Total_Calories",
           "target_variable": macro,
           "forbidden_reason": "compositional: total cannot cause its components"
       })


   # Rule: Total_Sugars_g is a subset of Carbohydrates_g (compositional)
   # Sugars cannot cause total carbs; forbid Total_Sugars_g -> Carbohydrates_g
   forbidden.append({
       "source_variable": "Total_Sugars_g",
       "target_variable": "Carbohydrates_g",
       "forbidden_reason": "compositional: sugars are a subset of carbohydrates"
   })


   # Rule: Systolic_BP and Diastolic_BP are simultaneous cardiac measurements;
   # neither causes the other in an interventional sense. Forbid both directions.
   forbidden.append({
       "source_variable": "Systolic_BP",
       "target_variable": "Diastolic_BP",
       "forbidden_reason": "simultaneous measurement: neither BP component causes the other"
   })
   forbidden.append({
       "source_variable": "Diastolic_BP",
       "target_variable": "Systolic_BP",
       "forbidden_reason": "simultaneous measurement: neither BP component causes the other"
   })


   # Deduplicate
   seen = set()
   unique_forbidden = []
   for row in forbidden:
       key = (row["source_variable"], row["target_variable"])
       if key not in seen:
           seen.add(key)
           unique_forbidden.append(row)


   pd.DataFrame(unique_forbidden).to_csv(
       os.path.join(BASE, "outputs/discovery/discovery_forbidden_edges.csv"), index=False
   )
   print(f"Saved discovery_forbidden_edges.csv ({len(unique_forbidden)} forbidden edges)")


   # ── Task F: Markdown rationale ──
   # Gather sample sizes for the markdown
   ss = {r["dataset_name"]: r for r in summary_rows}
   md = f"""# Discovery Input Preparation Summary


## Core and Extended Variable Sets
Two variable sets were prepared for causal discovery:


**Core set (11 variables):** Focuses on the primary research question — lifestyle/diet treatments and BMI as the outcome. Variables: `{', '.join(core_vars)}`.


**Extended set (14 variables):** Adds adiposity and physiology variables (`Waist_Circumference`, `Systolic_BP`, `Diastolic_BP`) to allow discovery of downstream health-state pathways.


Both sets are created from both the primary and sensitivity cleaned datasets, yielding four complete-case discovery-ready files per set type.


## Complete-Case Handling
- Complete-case subsetting was applied **separately** for each discovery set after variable selection.
- No imputation was performed. Rows with any `NaN` in the selected variable set were excluded from the complete-case version only.
- No rows were dropped globally from the cleaned datasets; the full subsets (with missingness) are also saved for reference.
- Sample sizes after complete-case handling:
 - Core primary: **{ss['discovery_core_primary_completecase']['n_rows']}** rows ({ss['discovery_core_primary_completecase']['dropped_due_to_missing']} dropped)
 - Extended primary: **{ss['discovery_extended_primary_completecase']['n_rows']}** rows ({ss['discovery_extended_primary_completecase']['dropped_due_to_missing']} dropped)
 - Core sensitivity: **{ss['discovery_core_sensitivity_completecase']['n_rows']}** rows ({ss['discovery_core_sensitivity_completecase']['dropped_due_to_missing']} dropped)
 - Extended sensitivity: **{ss['discovery_extended_sensitivity_completecase']['n_rows']}** rows ({ss['discovery_extended_sensitivity_completecase']['dropped_due_to_missing']} dropped)


## Tier Structure
Variables are organized into four directional tiers reflecting temporal and causal plausibility:


| Tier | Label | Variables |
|------|-------|-----------|
| 1 | Background / upstream | Age, Gender, Income_Ratio |
| 2 | Lifestyle and diet | Vigorous_Activity, Sedentary_Minutes, Total_Calories, Protein_g, Carbohydrates_g, Total_Sugars_g, Dietary_Fiber_g |
| 3 | Adiposity | BMI, Waist_Circumference |
| 4 | Physiology / health-state | Systolic_BP, Diastolic_BP |


- Tier 1 variables are treated as exogenous: no incoming edges are permitted.
- Within-tier edges are allowed for Tiers 2, 3, and 4.


## Forbidden Edge Logic
The following constraint rules are encoded in `discovery_forbidden_edges.csv`:


1. **No incoming edges into Tier 1 variables** (Age, Gender, Income_Ratio): These are background/exogenous variables that cannot be caused by any other variable in the dataset.
2. **No reverse cross-tier edges**: A variable in a higher-numbered tier cannot cause a variable in a lower-numbered tier. Specifically:
  - Tier 2 cannot cause Tier 1
  - Tier 3 cannot cause Tier 1 or Tier 2
  - Tier 4 cannot cause Tier 1, Tier 2, or Tier 3
3. **Within-tier edges are permitted** for Tiers 2, 3, and 4 (e.g., dietary variables may influence each other; BMI and Waist_Circumference may be bidirectionally related).
4. **Compositional Constraint (Total_Calories)**: Since total calories are functionally determined by macronutrient components, outgoing edges from `Total_Calories` to individual components (`Protein_g`, `Carbohydrates_g`, `Total_Sugars_g`, `Dietary_Fiber_g`) are forbidden (`Total_Calories -> component`). Conversely, components causing `Total_Calories` remains permitted.


These constraints will be translated into algorithm-specific syntax (e.g., `background_knowledge` for causal-learn) in the discovery phase.


## Notes
- This phase only prepares discovery inputs and constraint specifications. No causal discovery algorithm was executed.
- No imputation was performed at any stage.
- The sensitivity datasets use 1st/99th percentile winsorized values from Phase 2 and are intended for robustness checks only.
- The constraint specification is algorithm-agnostic and will be adapted to specific discovery method APIs in the next phase.
"""
   with open(os.path.join(BASE, "outputs/discovery/discovery_input_summary.md"), "w") as f:
       f.write(md)
   print("Saved discovery_input_summary.md")


if __name__ == "__main__":
   prepare_discovery()



