# -*- coding: utf-8 -*-
"""
Step 8 — Causal Inference (ATE estimation, refutation, sensitivity).


This script:
1. Loads the FINAL ADJUDICATED DAG from outputs/discovery/final_adjudicated_dag_edges.csv
  (single source of truth — no hardcoded edges).
2. Derives valid backdoor adjustment sets from the graph (parents of treatment),
  and validates them via d-separation.
3. Estimates the ATE of the four challenge treatments on BMI with DoWhy
  (OLS backdoor + a robustness method per treatment).
4. Runs refutation tests with statistically calibrated (SE-based) pass criteria.
5. Computes unobserved-confounding sensitivity using the Cinelli–Hazlett
  robustness value (RV), the correct nullification threshold.
"""


import os
import sys
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import statsmodels.api as sm
from networkx.algorithms.d_separation import is_d_separator


import dowhy
from dowhy import CausalModel


np.random.seed(42)


def parse_ci(ci):
   """Safely parse confidence intervals from different DoWhy/numpy formats."""
   if isinstance(ci, (tuple, list)):
       if len(ci) >= 2:
           return float(ci[0]), float(ci[1])
       elif len(ci) == 1:
           return parse_ci(ci[0])
   elif isinstance(ci, np.ndarray):
       ci_flat = ci.flatten()
       if len(ci_flat) >= 2:
           return float(ci_flat[0]), float(ci_flat[1])
   try:
       return float(ci[0]), float(ci[1])
   except Exception:
       return np.nan, np.nan


print("=== LIBRARY VERSIONS ===")
print(f"Python: {sys.version}")
print(f"Pandas: {pd.__version__}")
print(f"NumPy: {np.__version__}")
print(f"NetworkX: {nx.__version__}")
print(f"DoWhy: {dowhy.__version__}")


# Project root = parent of this src/ directory (portable, no private paths)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_READY_DIR = os.path.join(BASE_DIR, "data/analysis_ready")
CHOSEN_FILE = "discovery_core_primary_completecase.csv"
DATA_PATH = os.path.join(ANALYSIS_READY_DIR, CHOSEN_FILE)
print(f"Chosen Input Dataset: {CHOSEN_FILE}")


# ── 1. Load Data ──
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")


# ── 2. Load the Final Adjudicated DAG (single source of truth) ──
DAG_PATH = os.path.join(BASE_DIR, "outputs/discovery/final_adjudicated_dag_edges.csv")
if not os.path.exists(DAG_PATH):
   raise FileNotFoundError(
       f"final_adjudicated_dag_edges.csv not found at {DAG_PATH}. "
       "Complete the adjudication step (6_prepare_adjudication.py + human review) first."
   )
dag_df = pd.read_csv(DAG_PATH)
non_directed = dag_df[dag_df["edge_type"] != "directed"]
assert non_directed.empty, (
   f"Adjudicated DAG contains non-directed edges — resolve orientation first:\n{non_directed}"
)
PRIMARY_EDGES = [(r["source"], r["target"]) for _, r in dag_df.iterrows()]
print(f"Loaded adjudicated DAG: {len(PRIMARY_EDGES)} directed edges from {os.path.basename(DAG_PATH)}")


# ── 3. Build Graph and Validate ──
G = nx.DiGraph(PRIMARY_EDGES)
assert nx.is_directed_acyclic_graph(G), "CRITICAL ERROR: Graph is not a DAG (contains cycles)."
print("DAG Verification: PASSED (Graph is acyclic).")


missing_vars = set(G.nodes()) - set(df.columns)
assert not missing_vars, f"DAG variables missing from dataset: {missing_vars}"


OUTCOME = "BMI"
MEDIATOR = "Total_Calories"


# ── 4. Define Estimands; derive adjustment sets FROM THE GRAPH ──
# For a total effect, the parents of the treatment always constitute a valid
# backdoor adjustment set (assuming causal sufficiency of the DAG).
# For controlled direct effects (isocaloric), we adjust for parents(T) ∪ parents(M) \ {T, M}
# alongside conditioning on the mediator.
def parents(g, node):
   return set(g.predecessors(node))


ESTIMAND_SPECS = {
   "A": {"treatment": "Vigorous_Activity", "type": "total",
         "label": "Total Effect of Vigorous Physical Activity",
         "unit": "BMI points per change in Vigorous_Activity (0 to 1)"},
   "B": {"treatment": "Total_Calories", "type": "total",
         "label": "Total Effect of Total Calorie Intake",
         "unit": "BMI points per 1 kcal increase",
         "increment": 100, "increment_unit": "BMI points per +100 kcal increase"},
   "C": {"treatment": "Protein_g", "type": "total",
         "label": "Total Effect of Protein Intake",
         "unit": "BMI points per 1 g increase",
         "increment": 10, "increment_unit": "BMI points per +10 g increase"},
   "D": {"treatment": "Carbohydrates_g", "type": "total",
         "label": "Total Effect of Carbohydrate Intake",
         "unit": "BMI points per 1 g increase",
         "increment": 10, "increment_unit": "BMI points per +10 g increase"},
   "C_prime": {"treatment": "Protein_g", "type": "direct",
         "label": "Isocaloric (Controlled Direct) Effect of Protein Intake",
         "unit": "BMI points per 1 g increase (holding Total_Calories and its other parents constant)",
         "increment": 10, "increment_unit": "BMI points per +10 g increase"},
   "D_prime": {"treatment": "Carbohydrates_g", "type": "direct",
         "label": "Isocaloric (Controlled Direct) Effect of Carbohydrate Intake",
         "unit": "BMI points per 1 g increase (holding Total_Calories and its other parents constant)",
         "increment": 10, "increment_unit": "BMI points per +10 g increase"},
}


ESTIMANDS = {}
graph_notes = []
for est_id, spec in ESTIMAND_SPECS.items():
   t = spec["treatment"]
   has_path = True
   if spec["type"] == "total":
       adj = parents(G, t)
       # Note whether the graph even contains a causal path T -> ... -> BMI
       has_path = nx.has_path(G, t, OUTCOME)
       if not has_path:
           graph_notes.append(
               f"Estimand {est_id}: the adjudicated DAG contains NO directed path "
               f"{t} -> ... -> {OUTCOME}; the graph-implied total effect is zero. "
               f"The adjusted estimate below is therefore labeled a RESIDUAL "
               f"ASSOCIATION, not an ATE."
           )
   else:
       # Isocaloric CDE only meaningful if T -> M and M -> ... -> BMI exist
       if not (G.has_edge(t, MEDIATOR) or nx.has_path(G, t, MEDIATOR)):
           graph_notes.append(f"Estimand {est_id}: skipped — {t} is not a cause of {MEDIATOR} in the adjudicated DAG.")
           continue
       if not nx.has_path(G, MEDIATOR, OUTCOME):
           graph_notes.append(
               f"Estimand {est_id}: skipped — {MEDIATOR} has no directed path to {OUTCOME} in the "
               f"adjudicated DAG, so the isocaloric (controlled direct) effect equals the total effect "
               f"(Estimand {'C' if t == 'Protein_g' else 'D'})."
           )
           continue
       adj = (parents(G, t) | parents(G, MEDIATOR) | {MEDIATOR}) - {t}
   # Graph-consistent labeling: if the DAG implies a zero total effect,
   # the adjusted coefficient is a residual association, not a causal ATE.
   estimate_kind = "ATE" if has_path else "residual_association (graph-implied ATE = 0)"
   ESTIMANDS[est_id] = {**spec, "adj_set": adj, "estimate_kind": estimate_kind,
                        "has_causal_path": has_path}


for note in graph_notes:
   print(f"NOTE: {note}")


os.makedirs(os.path.join(BASE_DIR, "figures/inference"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "outputs/inference"), exist_ok=True)


# ── Validate each adjustment set using backdoor d-separation ──
validation_results = list(graph_notes)
for est_id, info in ESTIMANDS.items():
   treatment = info["treatment"]
   adj_set = info["adj_set"]
   est_type = info["type"]


   # 1. No-descendant check
   descendants = nx.descendants(G, treatment)
   if est_type == "total":
       violating = adj_set.intersection(descendants)
       assert len(violating) == 0, f"Estimand {est_id}: Total effect cannot adjust for descendant of treatment: {violating}"
   else:
       violating = adj_set.intersection(descendants) - {MEDIATOR}
       assert len(violating) == 0, f"Estimand {est_id}: CDE cannot adjust for non-mediator descendant: {violating}"


   # 2. Backdoor d-separation for treatment in G_bar_X
   G_bar_X = G.copy()
   G_bar_X.remove_edges_from(list(G.out_edges(treatment)))
   blocked_X = is_d_separator(G_bar_X, {treatment}, {OUTCOME}, adj_set)
   assert blocked_X, f"Estimand {est_id}: adjustment set does not d-separate treatment and {OUTCOME} in G_bar_X!"


   # 3. For direct effect, backdoor d-separation for the mediator in G_bar_M
   if est_type == "direct":
       G_bar_M = G.copy()
       G_bar_M.remove_edges_from(list(G.out_edges(MEDIATOR)))
       blocked_M = is_d_separator(G_bar_M, {MEDIATOR}, {OUTCOME}, (adj_set - {MEDIATOR}) | {treatment})
       assert blocked_M, f"Estimand {est_id}: adjustment set does not d-separate mediator and {OUTCOME} in G_bar_M!"


   msg = f"Estimand {est_id} ({info['label']}): Backdoor criterion holds (Z={sorted(adj_set)})."
   print(f"Validation: {msg}")
   validation_results.append(msg)


with open(os.path.join(BASE_DIR, "outputs/inference/adjustment_sets_validation.txt"), "w") as f:
   f.write("\n".join(validation_results))
print("Saved adjustment_sets_validation.txt")




# ── 5. Estimation, Refutation, and Sensitivity ──
ate_rows = []
ref_rows = []
sens_rows = []


for est_id, info in ESTIMANDS.items():
   treatment = info["treatment"]
   adj_set = info["adj_set"]
   est_type = info["type"]
   unit = info["unit"]


   subset_vars = [treatment, OUTCOME] + list(adj_set)
   df_clean = df[subset_vars].dropna().copy()
   n_used = len(df_clean)
   print(f"\n--- Estimand {est_id}: {info['label']} (N={n_used}) ---")


   model = CausalModel(
       data=df_clean,
       treatment=treatment,
       outcome=OUTCOME,
       common_causes=list(adj_set)
   )
   identified_estimand = model.identify_effect(proceed_when_unidentifiable=False)
   identified_set = set(identified_estimand.get_backdoor_variables())
   print(f"  Specified and identified backdoor set: {sorted(identified_set)}")


   # --- METHOD 1: Standard Linear Regression (DoWhy) ---
   est1 = model.estimate_effect(
       identified_estimand,
       method_name="backdoor.linear_regression"
   )
   point_est1 = est1.value
   ci1_low, ci1_high = parse_ci(est1.get_confidence_intervals())
   ate_rows.append({
       "estimand_id": est_id, "treatment": treatment, "estimand_type": est_type,
       "estimate_kind": info["estimate_kind"],
       "method": "linear_regression",
       "adjustment_set": "; ".join(sorted(adj_set)),
       "point_estimate": point_est1, "ci_low": ci1_low, "ci_high": ci1_high,
       "unit": unit, "n_used": n_used
   })
   print(f"  Method 1 (OLS) Point Estimate: {point_est1:.5f} ({unit})")
   print(f"  Method 1 Confidence Interval: [{ci1_low:.5f}, {ci1_high:.5f}]")


   if "increment" in info:
       inc = info["increment"]
       print(f"  Method 1 Policy-Relevant Increment (+{inc}): {point_est1 * inc:.5f} ({info['increment_unit']})")


   # Reference OLS fit with HC3 (used for SE-calibrated refutation thresholds & sensitivity)
   X_ref = sm.add_constant(df_clean[[treatment] + list(adj_set)])
   ols_ref = sm.OLS(df_clean[OUTCOME], X_ref).fit(cov_type="HC3")
   se_ref = ols_ref.bse[treatment]


   # --- METHOD 2: Robustness Method ---
   if est_id == "A":
       # Binary treatment: manual IPW with bootstrap CI (accounts for PS-estimation uncertainty)
       def ipw_estimate(d):
           X_log = sm.add_constant(d[list(adj_set)])
           ps = sm.Logit(d[treatment], X_log).fit(disp=0).predict(X_log)
           ps = np.clip(ps, 0.01, 0.99)
           t = d[treatment]
           w = t / ps + (1 - t) / (1 - ps)
           X_ols = sm.add_constant(d[treatment])
           return sm.WLS(d[OUTCOME], X_ols, weights=w).fit().params[treatment]


       point_est2 = ipw_estimate(df_clean)
       rng = np.random.RandomState(42)
       boot = []
       for _ in range(200):
           d_b = df_clean.sample(frac=1.0, replace=True, random_state=rng.randint(0, 2**31 - 1))
           try:
               boot.append(ipw_estimate(d_b))
           except Exception:
               continue
       ci2 = (np.percentile(boot, 2.5), np.percentile(boot, 97.5))
       ate_rows.append({
           "estimand_id": est_id, "treatment": treatment, "estimand_type": est_type,
           "estimate_kind": info["estimate_kind"],
           "method": "propensity_score_weighting_bootstrap",
           "adjustment_set": "; ".join(sorted(adj_set)),
           "point_estimate": point_est2, "ci_low": ci2[0], "ci_high": ci2[1],
           "unit": unit, "n_used": n_used
       })
       print(f"  Method 2 (IPW, bootstrap CI) Point Estimate: {point_est2:.5f}")
       print(f"  Method 2 Confidence Interval: [{ci2[0]:.5f}, {ci2[1]:.5f}]")
   else:
       # Continuous treatment: OLS with HC3 robust SEs — a genuinely different
       # inference procedure (robust to heteroskedasticity), unlike simple rescaling.
       point_est2 = ols_ref.params[treatment]
       ci2 = ols_ref.conf_int().loc[treatment].values
       ate_rows.append({
           "estimand_id": est_id, "treatment": treatment, "estimand_type": est_type,
           "estimate_kind": info["estimate_kind"],
           "method": "ols_hc3_robust_se",
           "adjustment_set": "; ".join(sorted(adj_set)),
           "point_estimate": point_est2, "ci_low": ci2[0], "ci_high": ci2[1],
           "unit": unit, "n_used": n_used
       })
       print(f"  Method 2 (OLS, HC3 robust SE) Point Estimate: {point_est2:.5f}")
       print(f"  Method 2 Confidence Interval: [{ci2[0]:.5f}, {ci2[1]:.5f}]")


   # --- Refutation Robustness Tests (SE-calibrated pass criteria) ---


   # Refuter 1: Placebo Treatment — permuted treatment should be statistically null
   df_pl = df_clean.copy()
   df_pl[treatment] = df_pl[treatment].sample(frac=1, random_state=42).values
   X_pl = sm.add_constant(df_pl[[treatment] + list(adj_set)])
   mod_pl = sm.OLS(df_pl[OUTCOME], X_pl).fit(cov_type="HC3")
   effect_pl = mod_pl.params[treatment]
   p_val_pl = mod_pl.pvalues[treatment]
   status_pl = "PASS" if p_val_pl > 0.05 else "FAIL"
   ref_rows.append({
       "estimand_id": est_id, "treatment": treatment,
       "refutation_type": "Placebo Treatment",
       "original_estimate": point_est1, "new_estimate": effect_pl,
       "p_value": p_val_pl, "status": status_pl,
       "notes": "Treatment permuted; PASS iff placebo effect not significant (p > 0.05)"
   })
   print(f"    Refutation (Placebo Treatment): {status_pl} (New effect: {effect_pl:.5f}, p-value: {p_val_pl:.5f})")


   # Refuter 2: Random Common Cause — estimate should move < 2 SE
   df_ns = df_clean.copy()
   df_ns["noise_cov"] = np.random.normal(size=len(df_ns))
   X_ns = sm.add_constant(df_ns[[treatment] + list(adj_set) + ["noise_cov"]])
   mod_ns = sm.OLS(df_ns[OUTCOME], X_ns).fit(cov_type="HC3")
   effect_ns = mod_ns.params[treatment]
   status_ns = "PASS" if abs(effect_ns - point_est1) < 2 * se_ref else "FAIL"
   ref_rows.append({
       "estimand_id": est_id, "treatment": treatment,
       "refutation_type": "Random Common Cause",
       "original_estimate": point_est1, "new_estimate": effect_ns,
       "p_value": mod_ns.pvalues[treatment], "status": status_ns,
       "notes": "Added gaussian noise covariate; PASS iff |shift| < 2*SE of original estimate"
   })
   print(f"    Refutation (Random Common Cause): {status_ns} (New effect: {effect_ns:.5f})")


   # Refuter 3: Data Subset (80%) — estimate should move < 2 SE of the subset estimate
   df_sub = df_clean.sample(frac=0.8, random_state=42)
   X_sub = sm.add_constant(df_sub[[treatment] + list(adj_set)])
   mod_sub = sm.OLS(df_sub[OUTCOME], X_sub).fit(cov_type="HC3")
   effect_sub = mod_sub.params[treatment]
   se_sub = mod_sub.bse[treatment]
   status_sub = "PASS" if abs(effect_sub - point_est1) < 2 * se_sub else "FAIL"
   ref_rows.append({
       "estimand_id": est_id, "treatment": treatment,
       "refutation_type": "Data Subset (80%)",
       "original_estimate": point_est1, "new_estimate": effect_sub,
       "p_value": mod_sub.pvalues[treatment], "status": status_sub,
       "notes": "Random 80% subset; PASS iff |shift| < 2*SE of subset estimate"
   })
   print(f"    Refutation (Data Subset): {status_sub} (New effect: {effect_sub:.5f})")


   # --- Unobserved Confounding Sensitivity: Cinelli–Hazlett Robustness Value ---
   # RV_q=1: the partial R^2 an unmeasured confounder needs with BOTH treatment
   # and outcome to fully explain away the estimate:
   #   f2 = t^2 / df_resid ;  RV = 0.5 * (sqrt(f^4 + 4 f^2) - f^2)
   try:
       t_stat = ols_ref.tvalues[treatment]
       df_resid = ols_ref.df_resid
       partial_r2 = (t_stat**2) / (t_stat**2 + df_resid)   # partial R^2 of treatment with outcome
       f2 = (t_stat**2) / df_resid
       rv = 0.5 * (np.sqrt(f2**2 + 4 * f2) - f2)
       sens_rows.append({
           "estimand_id": est_id, "treatment": treatment,
           "partial_r2_treatment_outcome": partial_r2,
           "robustness_value_rv": rv,
           "rv_pct": rv * 100,
           "t_statistic": t_stat,
           "notes": (f"Cinelli–Hazlett RV: an unmeasured confounder explaining "
                     f"{rv*100:.2f}% of the residual variance of BOTH treatment and outcome "
                     f"would fully nullify the estimate. Partial R^2 (treatment~outcome) = {partial_r2:.4f}.")
       })
       print(f"    Sensitivity: partial R^2 = {partial_r2:.5f}; Robustness Value RV = {rv*100:.3f}%")
   except Exception as e:
       sens_rows.append({
           "estimand_id": est_id, "treatment": treatment,
           "partial_r2_treatment_outcome": "", "robustness_value_rv": "",
           "rv_pct": "", "t_statistic": "",
           "notes": f"Sensitivity calculation failed: {e}"
       })
       print(f"    Sensitivity failed: {e}")


# Save CSV outputs
pd.DataFrame(ate_rows).to_csv(os.path.join(BASE_DIR, "outputs/inference/ate_results.csv"), index=False)
pd.DataFrame(ref_rows).to_csv(os.path.join(BASE_DIR, "outputs/inference/refutation_results.csv"), index=False)
pd.DataFrame(sens_rows).to_csv(os.path.join(BASE_DIR, "outputs/inference/sensitivity_results.csv"), index=False)
print("\nSaved ate_results.csv, refutation_results.csv, and sensitivity_results.csv")




# ── 6. Render DAG with Tier-colored nodes ──
tier_df = pd.read_csv(os.path.join(BASE_DIR, "outputs/discovery/discovery_tier_specification.csv"))
tier_map = {r["variable"]: r["tier"] for _, r in tier_df.iterrows()}
tier_colors = {1: "lightblue", 2: "lightgreen", 3: "orange"}


fig_dag, ax_dag = plt.subplots(figsize=(14, 7), facecolor="white")


dag_pos = {
   "Age":          (0.0, 0.82),
   "Gender":       (0.0, 0.50),
   "Income_Ratio": (0.0, 0.18),
   "Vigorous_Activity": (1.6, 0.76),
   "Sedentary_Minutes": (1.6, 0.24),
   "Protein_g":       (3.1, 0.79),
   "Carbohydrates_g": (3.1, 0.59),
   "Total_Sugars_g":  (3.1, 0.39),
   "Dietary_Fiber_g": (3.1, 0.19),
   "Total_Calories": (4.75, 0.49),
   "BMI": (6.5, 0.49),
}
dag_labels = {
   "Age": "Age", "Gender": "Gender", "Income_Ratio": "Income",
   "Vigorous_Activity": "Vigorous PA", "Sedentary_Minutes": "Sedentary",
   "Protein_g": "Protein", "Carbohydrates_g": "Carbohydrates",
   "Total_Sugars_g": "Sugars", "Dietary_Fiber_g": "Fiber",
   "Total_Calories": "Total Calories", "BMI": "BMI",
}


for node in G.nodes():
   nx.draw_networkx_nodes(
       G, pos=dag_pos, nodelist=[node],
       node_color=tier_colors.get(tier_map.get(node), "lightgrey"),
       node_size=2500, edgecolors="grey", linewidths=1.2, ax=ax_dag
   )
nx.draw_networkx_labels(G, pos=dag_pos, labels=dag_labels, font_size=9, font_weight="bold", ax=ax_dag)
nx.draw_networkx_edges(
   G, pos=dag_pos, edgelist=list(G.edges()),
   arrows=True, arrowstyle="-|>", arrowsize=18,
   edge_color="grey", width=1.5,
   connectionstyle="arc3,rad=0.08",
   node_size=2500, ax=ax_dag
)
ax_dag.set_title(f"FINAL ADJUDICATED IDENTIFICATION DAG ({len(PRIMARY_EDGES)} edges)\n(Nodes colored by Tier)",
                fontsize=13, fontweight="bold", pad=16)
ax_dag.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "figures/inference/dag_primary.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved dag_primary.png")




# ── 7. Generate Summary Report Markdown ──
md_content = f"""# Phase 5 Causal Inference Summary Report


This report presents the causal effect estimates for four lifestyle treatments on Body Mass Index (BMI) using the **final adjudicated DAG** ({len(PRIMARY_EDGES)} directed edges, loaded from `outputs/discovery/final_adjudicated_dag_edges.csv`).


## 1. Adjudicated DAG
The graph is strictly acyclic and fully directed. Adjustment sets were derived from the graph
(parents of the treatment for total effects; parents of treatment and mediator for isocaloric
controlled direct effects) and validated by backdoor d-separation checks.


## 2. Graph-Implied Identification Notes
"""
if graph_notes:
   for note in graph_notes:
       md_content += f"- {note}\n"
else:
   md_content += "- All estimands have directed causal paths to BMI in the adjudicated DAG.\n"


md_content += """
To prevent the **Table 2 fallacy**, each estimand was estimated using its own dedicated model and adjustment set.


## 3. Results Summary Table


Rows labeled *residual_association* correspond to treatments with **no directed causal
path to BMI in the adjudicated DAG**: the graph-implied ATE is exactly zero, and the
reported coefficient quantifies the remaining adjusted association only. It should NOT
be interpreted causally.


| Estimand ID | Treatment | Estimate Kind | Method | Point Estimate | 95% Confidence Interval | Unit | N Used |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
"""
for row in ate_rows:
   md_content += f"| `{row['estimand_id']}` | {row['treatment']} | {row['estimate_kind']} | {row['method']} | {row['point_estimate']:.5f} | [{row['ci_low']:.5f}, {row['ci_high']:.5f}] | {row['unit']} | {row['n_used']} |\n"


md_content += """
## 4. Refutation Results


| Estimand | Refuter | Original | New | Status |
| :--- | :--- | :---: | :---: | :---: |
"""
for row in ref_rows:
   md_content += f"| `{row['estimand_id']}` | {row['refutation_type']} | {row['original_estimate']:.5f} | {row['new_estimate']:.5f} | {row['status']} |\n"


md_content += """
Pass criteria are statistically calibrated: placebo effects must be non-significant (p > 0.05);
noise-covariate and subset shifts must remain within 2 standard errors.


## 5. Unobserved-Confounding Sensitivity (Cinelli–Hazlett Robustness Values)


| Estimand | Partial R² (T~Y) | Robustness Value (RV) |
| :--- | :---: | :---: |
"""
for row in sens_rows:
   if row["robustness_value_rv"] != "":
       md_content += f"| `{row['estimand_id']}` | {row['partial_r2_treatment_outcome']:.4f} | {row['rv_pct']:.2f}% |\n"


md_content += """
The Robustness Value (RV) is the partial R² an unmeasured confounder would need with **both**
the treatment and the outcome (given the adjustment set) to reduce the estimate to zero.
Larger RV = more robust estimate.
"""


with open(os.path.join(BASE_DIR, "outputs/inference/summary_report.md"), "w") as f:
   f.write(md_content)
print("Saved summary_report.md")




# ── 8. Print Console Summary Table ──
print("\n" + "="*100)
print("FINAL CONSOLE SUMMARY TABLE (POINT ESTIMATES AND CIs)")
print("="*100)
print(f"{'ID':8s} | {'Treatment':20s} | {'Type':7s} | {'Method':34s} | {'Estimate':10s} | {'95% CI':24s}")
print("-"*100)
for row in ate_rows:
   ci_str = f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
   print(f"{row['estimand_id']:8s} | {row['treatment']:20s} | {row['estimand_type']:7s} | {row['method']:34s} | {row['point_estimate']:10.5f} | {ci_str:24s}")
print("="*100)