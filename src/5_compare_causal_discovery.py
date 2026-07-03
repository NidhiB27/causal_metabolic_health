"""
Step 5 — Compare Discovery Methods and Select a Base Graph.


Compares the learned graphs (SHD, adjacency/directed-edge Jaccard, BMI parent
sets), measures within-method robustness across dataset versions, and selects
the base graph for adjudication via a composite score (constraint violations,
robustness, parsimony).


Outputs: outputs/discovery/discovery_method_comparison_metrics.csv,
        selected_graph_edges.csv, selected_method.json,
        discovery_phase4b_comparison_summary.md
Run: python src/5_compare_causal_discovery.py (requires Step 4)
"""
import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


METHODS = ["PC", "GES", "DirectLiNGAM"]
METHOD_FILE_PREFIX = {"PC": "pc", "GES": "ges", "DirectLiNGAM": "directlingam"}
DATASETS = ["core_primary", "extended_primary", "core_sensitivity"]
KEY_NODES = ["BMI", "Vigorous_Activity", "Total_Calories", "Protein_g", "Carbohydrates_g"]


# Core variable set (11 vars) — max possible directed edges = 11*10 = 110
CORE_VARS = ["Age", "Gender", "Income_Ratio", "Vigorous_Activity", "Sedentary_Minutes",
            "Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g",
            "Dietary_Fiber_g", "BMI"]
EXTENDED_VARS = CORE_VARS + ["Waist_Circumference", "Systolic_BP", "Diastolic_BP"]




def load_edges(method, dataset):
   prefix = METHOD_FILE_PREFIX[method]
   path = os.path.join(BASE, f"outputs/discovery/{prefix}_{dataset}_edges.csv")
   if not os.path.exists(path):
       raise FileNotFoundError(f"Missing: {path}")
   df = pd.read_csv(path)
   return df




def directed_set(edges_df):
   return set((r["source"], r["target"]) for _, r in edges_df.iterrows() if r["edge_type"] == "directed")




def adjacency_set(edges_df):
   adj = set()
   for _, r in edges_df.iterrows():
       pair = tuple(sorted([r["source"], r["target"]]))
       adj.add(pair)
   return adj




def jaccard(set_a, set_b):
   union = set_a | set_b
   if len(union) == 0:
       return float("nan")     # FIX M3: empty/empty is undefined, not identical
   return round(len(set_a & set_b) / len(union), 4)




def get_parents(edges_df, node):
   parents = set()
   for _, r in edges_df.iterrows():
       if r["target"] == node and r["edge_type"] == "directed":
           parents.add(r["source"])
   return parents




def parent_changes(parents_base, parents_compare):
   added = parents_compare - parents_base
   dropped = parents_base - parents_compare
   parts = []
   if added:
       parts.append(f"+{','.join(sorted(added))}")
   if dropped:
       parts.append(f"-{','.join(sorted(dropped))}")
   return "; ".join(parts) if parts else "no change"




def count_constraint_violations(edges_df, forbidden_df):
   dir_edges = directed_set(edges_df)
   count = 0
   for _, r in forbidden_df.iterrows():
       if (r["source_variable"], r["target_variable"]) in dir_edges:
           count += 1
   return count




def max_directed_edges(n_vars):
   return n_vars * (n_vars - 1)




def run_comparison():
   # Validate inputs
   required = []
   for m in METHODS:
       for d in DATASETS:
           required.append(f"outputs/discovery/{METHOD_FILE_PREFIX[m]}_{d}_edges.csv")
   required += [
       "outputs/discovery/discovery_run_log.csv",
       "outputs/discovery/discovery_phase4a_execution_summary.md",
       "outputs/discovery/discovery_tier_specification.csv",
       "outputs/discovery/discovery_forbidden_edges.csv",
   ]
   for f in required:
       full = os.path.join(BASE, f)
       if not os.path.exists(full):
           raise FileNotFoundError(f"Required input missing: {full}")


   forbidden_df = pd.read_csv(os.path.join(BASE, "outputs/discovery/discovery_forbidden_edges.csv"))


   # Load all 9 graphs and identify any failed/empty runs
   graphs = {}
   failed_runs = []
  
   run_log_df = pd.read_csv(os.path.join(BASE, "outputs/discovery/discovery_run_log.csv"))
   run_status = {}
   for _, row in run_log_df.iterrows():
       run_status[(row["method_name"], row["dataset_name"])] = row["run_completed"]


   for m in METHODS:
       for d in DATASETS:
           edf = load_edges(m, d)
           graphs[(m, d)] = edf
           # Check if failed or empty
           is_completed = run_status.get((m, d), "yes")
           if is_completed == "no" or len(edf) == 0:
               print(f"    FIX M3 WARNING: Excluded failed/empty run {m} on {d} from downstream comparison.")
               failed_runs.append((m, d))


   # ── Task C: Main cross-method metrics on core_primary ──
   comparison_rows = []
   for m in METHODS:
       if (m, "core_primary") in failed_runs:
           row = {
               "method_name": m,
               "dataset_name": "core_primary",
               "edge_count": 0,
               "graph_density": 0.0,
               "constraint_violation_count": 0,
           }
           for node in KEY_NODES:
               col_name = node.lower() + "_parents" if node != "BMI" else "bmi_parents"
               if node == "BMI": col_name = "bmi_parents"
               elif node == "Vigorous_Activity": col_name = "vigorous_activity_parents"
               elif node == "Total_Calories": col_name = "total_calories_parents"
               elif node == "Protein_g": col_name = "protein_g_parents"
               elif node == "Carbohydrates_g": col_name = "carbohydrates_g_parents"
               row[col_name] = "excluded (failed/empty run)"
           comparison_rows.append(row)
           continue


       edf = graphs[(m, "core_primary")]
       n_vars = len(CORE_VARS)
       ec = len(edf)
       density = round(ec / max_directed_edges(n_vars), 4)
       cv = count_constraint_violations(edf, forbidden_df)
       row = {
           "method_name": m,
           "dataset_name": "core_primary",
           "edge_count": ec,
           "graph_density": density,
           "constraint_violation_count": cv,
       }
       for node in KEY_NODES:
           col_name = node.lower() + "_parents" if node != "BMI" else "bmi_parents"
           if node == "BMI":
               col_name = "bmi_parents"
           elif node == "Vigorous_Activity":
               col_name = "vigorous_activity_parents"
           elif node == "Total_Calories":
               col_name = "total_calories_parents"
           elif node == "Protein_g":
               col_name = "protein_g_parents"
           elif node == "Carbohydrates_g":
               col_name = "carbohydrates_g_parents"
           parents = get_parents(edf, node)
           row[col_name] = ", ".join(sorted(parents)) if parents else "(none)"
       comparison_rows.append(row)


   comp_df = pd.DataFrame(comparison_rows)
   comp_df.to_csv(os.path.join(BASE, "outputs/discovery/discovery_method_comparison_metrics.csv"), index=False)
   print("Saved discovery_method_comparison_metrics.csv")


   # ── Pairwise Jaccard on core_primary ──
   adj_sets_cp = {m: adjacency_set(graphs[(m, "core_primary")]) for m in METHODS if (m, "core_primary") not in failed_runs}
   dir_sets_cp = {m: directed_set(graphs[(m, "core_primary")]) for m in METHODS if (m, "core_primary") not in failed_runs}


   pairwise_adj = {}
   pairwise_dir = {}
   for i, m1 in enumerate(METHODS):
       for m2 in METHODS[i+1:]:
           if m1 in adj_sets_cp and m2 in adj_sets_cp:
               pairwise_adj[(m1, m2)] = jaccard(adj_sets_cp[m1], adj_sets_cp[m2])
               pairwise_dir[(m1, m2)] = jaccard(dir_sets_cp[m1], dir_sets_cp[m2])
           else:
               pairwise_adj[(m1, m2)] = float("nan")
               pairwise_dir[(m1, m2)] = float("nan")


   # ── Task D: Robustness metrics ──
   robustness_rows = []
   comparisons = [
       ("core_primary_vs_extended_primary", "core_primary", "extended_primary"),
       ("core_primary_vs_core_sensitivity", "core_primary", "core_sensitivity"),
   ]
   for m in METHODS:
       for comp_name, base_ds, comp_ds in comparisons:
           if (m, base_ds) in failed_runs or (m, comp_ds) in failed_runs:
               # Exclude from robustness Jaccard
               adj_j = float("nan")
               dir_j = float("nan")
               p_base_len = len(graphs[(m, base_ds)]) if (m, base_ds) not in failed_runs else 0
               p_comp_len = len(graphs[(m, comp_ds)]) if (m, comp_ds) not in failed_runs else 0
               row = {
                   "method_name": m,
                   "comparison_name": comp_name,
                   "adjacency_jaccard": adj_j,
                   "directed_jaccard": dir_j,
                   "edge_count_base": p_base_len,
                   "edge_count_compare": p_comp_len,
               }
               for node in KEY_NODES:
                   col = node.lower() + "_parent_changes" if node != "BMI" else "bmi_parent_changes"
                   if node == "BMI": col = "bmi_parent_changes"
                   elif node == "Vigorous_Activity": col = "vigorous_activity_parent_changes"
                   elif node == "Total_Calories": col = "total_calories_parent_changes"
                   elif node == "Protein_g": col = "protein_g_parent_changes"
                   elif node == "Carbohydrates_g": col = "carbohydrates_g_parent_changes"
                   row[col] = "excluded (failed/empty run)"
               row["notes"] = "excluded due to failed/empty run"
           else:
               base_edf = graphs[(m, base_ds)]
               comp_edf = graphs[(m, comp_ds)]


               adj_j = jaccard(adjacency_set(base_edf), adjacency_set(comp_edf))
               dir_j = jaccard(directed_set(base_edf), directed_set(comp_edf))


               row = {
                   "method_name": m,
                   "comparison_name": comp_name,
                   "adjacency_jaccard": adj_j,
                   "directed_jaccard": dir_j,
                   "edge_count_base": len(base_edf),
                   "edge_count_compare": len(comp_edf),
               }
               for node in KEY_NODES:
                   col = node.lower() + "_parent_changes" if node != "BMI" else "bmi_parent_changes"
                   if node == "BMI":
                       col = "bmi_parent_changes"
                   elif node == "Vigorous_Activity":
                       col = "vigorous_activity_parent_changes"
                   elif node == "Total_Calories":
                       col = "total_calories_parent_changes"
                   elif node == "Protein_g":
                       col = "protein_g_parent_changes"
                   elif node == "Carbohydrates_g":
                       col = "carbohydrates_g_parent_changes"
                   p_base = get_parents(base_edf, node)
                   p_comp = get_parents(comp_edf, node)
                   row[col] = parent_changes(p_base, p_comp)


               row["notes"] = ""
           robustness_rows.append(row)


   rob_df = pd.DataFrame(robustness_rows)
   rob_df.to_csv(os.path.join(BASE, "outputs/discovery/discovery_robustness_metrics.csv"), index=False)
   print("Saved discovery_robustness_metrics.csv")


   # ── Key node parent sets for all 9 runs ──
   parent_rows = []
   for m in METHODS:
       for d in DATASETS:
           edf = graphs[(m, d)]
           for node in KEY_NODES:
               parents = get_parents(edf, node)
               parent_rows.append({
                   "method_name": m,
                   "dataset_name": d,
                   "node_name": node,
                   "parent_set": ", ".join(sorted(parents)) if parents else "(none)"
               })
   parent_df = pd.DataFrame(parent_rows)
   parent_df.to_csv(os.path.join(BASE, "outputs/discovery/discovery_key_node_parent_sets.csv"), index=False)
   print("Saved discovery_key_node_parent_sets.csv")


   # ── Similarity heatmap ──
   labels = METHODS
   adj_matrix = np.ones((3, 3))
   dir_matrix = np.ones((3, 3))
   for i, m1 in enumerate(METHODS):
       for j, m2 in enumerate(METHODS):
           if i < j:
               adj_matrix[i, j] = adj_matrix[j, i] = pairwise_adj[(m1, m2)]
               dir_matrix[i, j] = dir_matrix[j, i] = pairwise_dir[(m1, m2)]


   fig, axes = plt.subplots(1, 2, figsize=(14, 5))
   sns.heatmap(adj_matrix, annot=True, fmt=".3f", cmap="YlGnBu", xticklabels=labels,
               yticklabels=labels, vmin=0, vmax=1, ax=axes[0], square=True, annot_kws={"size": 11})
   axes[0].set_title("Adjacency Jaccard (Core Primary)", fontweight="bold", fontsize=12)
   axes[0].tick_params(labelsize=10)


   sns.heatmap(dir_matrix, annot=True, fmt=".3f", cmap="YlOrRd", xticklabels=labels,
               yticklabels=labels, vmin=0, vmax=1, ax=axes[1], square=True, annot_kws={"size": 11})
   axes[1].set_title("Directed-Edge Jaccard (Core Primary)", fontweight="bold", fontsize=12)
   axes[1].tick_params(labelsize=10)


   plt.tight_layout()
   os.makedirs(os.path.join(BASE, "figures/discovery"), exist_ok=True)
   plt.savefig(os.path.join(BASE, "figures/discovery/discovery_method_similarity_heatmap.png"), dpi=150)
   plt.close()
   print("Saved discovery_method_similarity_heatmap.png")


   # ── Gather data for markdown ──
   # BMI parent analysis, excluding failed/empty runs
   bmi_parents_cp = {}
   for m in METHODS:
       if (m, "core_primary") not in failed_runs:
           bmi_parents_cp[m] = get_parents(graphs[(m, "core_primary")], "BMI")
       else:
           bmi_parents_cp[m] = set()


   bmi_all = set()
   for m, s in bmi_parents_cp.items():
       if (m, "core_primary") not in failed_runs:
           bmi_all |= s


   valid_bmi_sets = [s for m, s in bmi_parents_cp.items() if (m, "core_primary") not in failed_runs]
   bmi_stable = set.intersection(*valid_bmi_sets) if valid_bmi_sets and all(len(s) > 0 for s in valid_bmi_sets) else set()
   bmi_disputed = bmi_all - bmi_stable


   # Treatment parent analysis
   treatment_parents_cp = {}
   for node in ["Vigorous_Activity", "Total_Calories", "Protein_g", "Carbohydrates_g"]:
       treatment_parents_cp[node] = {}
       for m in METHODS:
           if (m, "core_primary") not in failed_runs:
               treatment_parents_cp[node][m] = get_parents(graphs[(m, "core_primary")], node)
           else:
               treatment_parents_cp[node][m] = set()


   # Constraint violations
   cv_counts = {}
   for m in METHODS:
       if (m, "core_primary") not in failed_runs:
           cv_counts[m] = count_constraint_violations(graphs[(m, "core_primary")], forbidden_df)
       else:
           cv_counts[m] = 0


   # Edge counts
   ec_cp = {}
   for m in METHODS:
       if (m, "core_primary") not in failed_runs:
           ec_cp[m] = len(graphs[(m, "core_primary")])
       else:
           ec_cp[m] = 0


   valid_methods = [m for m in METHODS if (m, "core_primary") not in failed_runs]
   if valid_methods:
       sparsest = min(valid_methods, key=lambda m: ec_cp[m])
       densest = max(valid_methods, key=lambda m: ec_cp[m])
   else:
       sparsest = "None"
       densest = "None"


   # Robustness summary
   rob_summary = {}
   for m in METHODS:
       rob_summary[m] = {}
       for _, row in rob_df[rob_df["method_name"] == m].iterrows():
           rob_summary[m][row["comparison_name"]] = {
               "adj_j": row["adjacency_jaccard"],
               "dir_j": row["directed_jaccard"],
           }


   # Recommendation logic
   # Score: lower violations, higher robustness, sparser (more interpretable)
   scores = {}
   for m in METHODS:
       if (m, "core_primary") in failed_runs:
           scores[m] = -9999.0  # highly penalize failed/empty runs
           continue
       cv = cv_counts[m]
       avg_adj_rob = np.nanmean([rob_summary[m][c]["adj_j"] for c in rob_summary[m]])
       avg_dir_rob = np.nanmean([rob_summary[m][c]["dir_j"] for c in rob_summary[m]])
       if np.isnan(avg_adj_rob): avg_adj_rob = 0.0
       if np.isnan(avg_dir_rob): avg_dir_rob = 0.0
       # Penalize violations heavily, reward robustness, slight preference for sparsity
       score = -cv * 10 + avg_adj_rob * 5 + avg_dir_rob * 5 - ec_cp[m] * 0.05
       scores[m] = score


   recommended = max(scores, key=scores.get) if any((m, "core_primary") not in failed_runs for m in METHODS) else "None"


   # ── Write selected_method.json and selected_graph_edges.csv ──
   score_breakdown = {}
   for m in METHODS:
       avg_adj = np.nanmean([rob_summary[m][c]["adj_j"] for c in rob_summary[m]])
       avg_dir = np.nanmean([rob_summary[m][c]["dir_j"] for c in rob_summary[m]])
       if np.isnan(avg_adj): avg_adj = 0.0
       if np.isnan(avg_dir): avg_dir = 0.0
       score_breakdown[m] = {
           "violations": cv_counts.get(m, 0),
           "adj_robustness": round(float(avg_adj), 4),
           "dir_robustness": round(float(avg_dir), 4),
           "edge_count": ec_cp.get(m, 0),
           "final_score": round(float(scores.get(m, -9999.0)), 4),
       }


   if recommended == "PC":
       rationale = ("PC was selected as the starting graph because it produced a relatively sparse, "
                    "interpretable graph with full background-knowledge enforcement via BackgroundKnowledge "
                    "and post-fit constraint checking. It showed reasonable robustness across dataset versions "
                    "and preserves structural uncertainty through undirected/ambiguous edges rather than forcing "
                    "orientations. As a constraint-based method, PC's edges reflect conditional independence "
                    "structure consistent with the causal Markov assumption underlying DAG-based inference.")
   elif recommended == "DirectLiNGAM":
       rationale = ("DirectLiNGAM was selected because it produced a fully directed graph with full constraint "
                    "enforcement, leveraging non-Gaussianity for edge orientation beyond conditional independence "
                    "alone. It showed reasonable robustness across dataset versions and its fully directed output "
                    "is directly usable for adjustment-set identification. Its assumption of linear non-Gaussian "
                    "mechanisms should be noted as a limitation.")
   elif recommended == "GES":
       rationale = ("GES was selected as the score-optimal graph under BIC scoring. However, GES was run without "
                    "native background knowledge constraints, so its output required post-fit enforcement only. "
                    "Constraint violations should be reviewed carefully in adjudication.")
   else:
       rationale = "No valid method could be selected due to failed/empty runs."


   selected_json = {
       "selected_method": recommended,
       "dataset": "core_primary",
       "score_breakdown": score_breakdown,
       "selection_rationale": rationale,
   }
   json_path = os.path.join(BASE, "outputs/discovery/selected_method.json")
   with open(json_path, "w") as f:
       json.dump(selected_json, f, indent=2)
   print(f"Saved selected_method.json (selected: {recommended})")


   # Copy the selected method's core_primary edge list
   if recommended != "None":
       selected_prefix = METHOD_FILE_PREFIX[recommended]
       selected_edges_path = os.path.join(BASE, f"outputs/discovery/{selected_prefix}_core_primary_edges.csv")
       selected_edges_df = pd.read_csv(selected_edges_path)
       out_path = os.path.join(BASE, "outputs/discovery/selected_graph_edges.csv")
       selected_edges_df.to_csv(out_path, index=False)
       print(f"Saved selected_graph_edges.csv ({len(selected_edges_df)} edges from {recommended})")


   # ── Markdown summary ──
   md = f"""# Phase 4B Discovery Comparison Summary


## Main Metrics Used
The following fixed metric set was used in this phase (no ground-truth metrics were used):
1. **Edge count / density**: Total edges and ratio to maximum possible directed edges.
2. **Adjacency Jaccard similarity**: Pairwise agreement on undirected adjacency (ignoring direction).
3. **Directed-edge Jaccard similarity**: Pairwise agreement on exact directed edges.
4. **BMI parent-set comparison**: Parents of BMI across methods and robustness datasets.
5. **Treatment parent-set comparison**: Parents of Vigorous_Activity, Total_Calories, Protein_g, Carbohydrates_g.
6. **Constraint-violation count**: Number of forbidden directed edges present in each graph.
7. **Robustness Jaccard across dataset versions**: Within-method stability when changing variable set or using winsorized data.


## Cross-Method Comparison on Core Primary


### Edge Count and Density
| Method | Edge Count | Density |
|--------|-----------|---------|
| PC | {ec_cp['PC']} | {round(ec_cp['PC'] / max_directed_edges(11), 4)} |
| GES | {ec_cp['GES']} | {round(ec_cp['GES'] / max_directed_edges(11), 4)} |
| DirectLiNGAM | {ec_cp['DirectLiNGAM']} | {round(ec_cp['DirectLiNGAM'] / max_directed_edges(11), 4)} |


**{sparsest}** produced the sparsest graph; **{densest}** produced the densest.


### Pairwise Similarity (Core Primary)
| Pair | Adjacency Jaccard | Directed-Edge Jaccard |
|------|------------------|----------------------|
"""
   for i, m1 in enumerate(METHODS):
       for m2 in METHODS[i+1:]:
           md += f"| {m1} vs {m2} | {pairwise_adj[(m1, m2)]} | {pairwise_dir[(m1, m2)]} |\n"


   md += f"""
### Interpretation
- Adjacency agreement indicates how much the methods agree on which pairs of variables are connected, regardless of direction.
- Directed-edge agreement is stricter and reflects agreement on both connection and orientation.
- Lower directed-edge Jaccard relative to adjacency Jaccard indicates that methods often agree a connection exists but disagree on direction.


## Robustness Across Dataset Versions


| Method | Comparison | Adj Jaccard | Dir Jaccard | Edge Count (Base→Compare) |
|--------|-----------|------------|------------|--------------------------|
"""
   for m in METHODS:
       for comp_name, base_ds, comp_ds in comparisons:
           rr = rob_summary[m][comp_name]
           md += f"| {m} | {comp_name} | {rr['adj_j']} | {rr['dir_j']} | {ec_cp[m]}→{len(graphs[(m, comp_ds)])} |\n"


   md += f"""
### Interpretation
- Higher Jaccard values indicate greater stability when changing the variable set (extended) or using winsorized data (sensitivity).
- Methods with high robustness scores are less likely to produce fragile structures that depend on specific preprocessing choices.


## BMI Parent-Set Comparison


### Core Primary BMI Parents by Method
| Method | BMI Parents |
|--------|------------|
"""
   for m in METHODS:
       ps = ", ".join(sorted(bmi_parents_cp[m])) if bmi_parents_cp[m] else "(none)"
       md += f"| {m} | {ps} |\n"


   md += f"""
### Stability Assessment
- **Stable BMI parents** (present in all 3 methods): {', '.join(sorted(bmi_stable)) if bmi_stable else '(none)'}
- **Disputed BMI parents** (present in some but not all): {', '.join(sorted(bmi_disputed)) if bmi_disputed else '(none)'}


### Robustness of BMI Parents Within Methods
"""
   for m in METHODS:
       md += f"**{m}:**\n"
       for comp_name, base_ds, comp_ds in comparisons:
           p_base = get_parents(graphs[(m, base_ds)], "BMI")
           p_comp = get_parents(graphs[(m, comp_ds)], "BMI")
           change = parent_changes(p_base, p_comp)
           md += f"- {comp_name}: {change}\n"
       md += "\n"


   md += """## Treatment Parent-Set Comparison


"""
   for node in ["Vigorous_Activity", "Total_Calories", "Protein_g", "Carbohydrates_g"]:
       md += f"### {node} Parents (Core Primary)\n| Method | Parents |\n|--------|--------|\n"
       for m in METHODS:
           ps = ", ".join(sorted(treatment_parents_cp[node][m])) if treatment_parents_cp[node][m] else "(none)"
           md += f"| {m} | {ps} |\n"


       all_parents = set()
       for s in treatment_parents_cp[node].values():
           all_parents |= s
       stable = set.intersection(*treatment_parents_cp[node].values()) if all(len(s) > 0 for s in treatment_parents_cp[node].values()) else set()
       disputed = all_parents - stable
       md += f"\n- Stable parents: {', '.join(sorted(stable)) if stable else '(none)'}\n"
       md += f"- Disputed parents: {', '.join(sorted(disputed)) if disputed else '(none)'}\n\n"


   md += f"""## Constraint-Violation Assessment


| Method | Constraint Violations | Constraints Applied in Phase 4A |
|--------|----------------------|-------------------------------|
| PC | {cv_counts['PC']} | Full (BackgroundKnowledge + post-fit enforcement) |
| GES | {cv_counts['GES']} | Post-fit enforcement only (no native BK support) |
| DirectLiNGAM | {cv_counts['DirectLiNGAM']} | Full (prior_knowledge matrix + post-fit enforcement) |


**Constraint enforcement note:** All three methods now receive identical post-fit `enforce_constraints` processing, which reverses or drops edges that violate the forbidden-edge specification. PC and DirectLiNGAM additionally receive pre-fit constraints (BackgroundKnowledge and prior_knowledge matrix, respectively), while GES relies on post-fit enforcement alone. Because the same post-fit pass is applied uniformly, violation counts are directly comparable across methods — any remaining violations indicate edges that survived both pre-fit and post-fit enforcement (e.g., due to Meek rule overrides in PC).


## Recommended Starting Graph for Final Adjudication


**Recommended starting graph: {recommended} (core primary)**


Justification:
"""
   if recommended == "PC":
       md += """- PC produced a relatively sparse graph, which aids interpretability for downstream treatment-effect identification.
- PC respected all tier constraints (full background knowledge was applied), resulting in low/zero constraint violations.
- PC's output preserves both directed and undirected/ambiguous edges, which honestly reflects structural uncertainty rather than forcing orientations.
- PC showed reasonable robustness across dataset versions.
- As a constraint-based method, PC's edges reflect conditional independence structure in the data, which aligns well with the causal Markov assumption underlying DAG-based inference.
"""
   elif recommended == "DirectLiNGAM":
       md += """- DirectLiNGAM produced a fully directed graph with full constraint enforcement, resulting in low/zero constraint violations.
- DirectLiNGAM leverages non-Gaussianity for edge orientation, providing additional identification power beyond conditional independence alone.
- DirectLiNGAM showed reasonable robustness across dataset versions.
- The fully directed output is directly usable for adjustment-set identification in the next phase.
- However, DirectLiNGAM's assumption of linear non-Gaussian mechanisms should be kept in mind as a limitation.
"""
   else:
       md += """- GES produced a score-optimal graph under BIC scoring.
- However, GES was run without background knowledge constraints, so its output may contain edges that violate domain-informed tier structure.
- Constraint violations should be manually reviewed and corrected in the adjudication phase.
"""


   # Notes and Limitations with explicit flagging of failed/empty runs
   failed_runs_str = ", ".join([f"{m} ({d})" for m, d in failed_runs]) if failed_runs else "None"
   md += f"""
**This recommendation is a starting point only.** The final DAG must be reviewed and potentially adjusted based on domain knowledge, constraint compliance, and plausibility assessment in the next phase.


## Notes and Limitations
- **Failed or empty runs detected:** {failed_runs_str}
- No ground-truth DAG exists for this observational dataset. All metrics are relative comparisons, not accuracy measures.
- GES was unconstrained in Phase 4A due to library limitations. Its violation count reflects freely learned edges conflicting with tier structure, not algorithmic failure.
- Undirected and ambiguous edges (from PC and GES) were included in adjacency Jaccard but excluded from directed-edge Jaccard. This means directed Jaccard may understate agreement for methods that leave some edges unoriented.
- DirectLiNGAM always returns fully directed edges, which inflates its directed-edge count relative to PC's partially oriented output.
- No causal inference was performed in this phase.
- No new discovery runs were executed.
"""


   with open(os.path.join(BASE, "outputs/discovery/discovery_phase4b_comparison_summary.md"), "w") as f:
       f.write(md)
   print("Saved discovery_phase4b_comparison_summary.md")


   # Print summary for chat
   print(f"\n=== PHASE 4B SUMMARY ===")
   print(f"Sparsest method: {sparsest} ({ec_cp[sparsest]} edges)")
   print(f"Densest method: {densest} ({ec_cp[densest]} edges)")
   print(f"Constraint violations: PC={cv_counts['PC']}, GES={cv_counts['GES']}, DirectLiNGAM={cv_counts['DirectLiNGAM']}")
   print(f"Stable BMI parents: {sorted(bmi_stable) if bmi_stable else '(none)'}")
   print(f"Disputed BMI parents: {sorted(bmi_disputed) if bmi_disputed else '(none)'}")
   print(f"Recommended starting graph: {recommended}")
   for m in METHODS:
       print(f"  {m} robustness: adj={[rob_summary[m][c]['adj_j'] for c in rob_summary[m]]}, dir={[rob_summary[m][c]['dir_j'] for c in rob_summary[m]]}")




if __name__ == "__main__":
   run_comparison()


