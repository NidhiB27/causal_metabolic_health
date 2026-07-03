"""
Step 6 — Prepare the manual Adjudication Worksheet.


Builds an edge-by-edge review worksheet for the selected base graph: for every
candidate edge it records cross-method support, robustness across dataset
versions, tier/forbidden-edge checks, and KCI confidence flags. A manual
reviews this worksheet and writes the final DAG to
outputs/discovery/final_adjudicated_dag_edges.csv (consumed by Steps 7-8).


Outputs: outputs/discovery/discovery_adjudication_worksheet.csv,
        discovery_adjudication_prep_summary.md
Run: python src/6_prepare_adjudication.py (requires Step 5)
"""
"""Phase 5A — Adjudication preparation.


Builds a manual-review worksheet that merges evidence from three causal
discovery methods (PC, GES, DirectLiNGAM) with domain background knowledge
(tier ordering, forbidden edges). The output is NOT a final DAG: every row
carries an `initial_recommendation` that a manual adjudicator must confirm,
reverse, or overrule.


Heuristic design choices (hand-tuned judgment calls, not calibrated
statistics; also documented in the generated summary markdown):


1. MULTI_METHOD_SUPPORT_MIN = 2
  An edge is labeled "supported_by_multiple_methods" when at least 2 of the
  3 methods (base + references) show the adjacency. With only 3 methods this
  is a weak bar — it means "base + any one reference" — and should be read
  as "not method-idiosyncratic", not as strong evidence.


2. ROBUSTNESS_SUPPORT_MIN = 4 (of 6 robustness runs)
  Each method contributes 2 robustness runs (extended_primary,
  core_sensitivity), giving 6 total. Presence in >= 4 (a two-thirds
  majority) earns the "robust_across_runs" label.


3. LOW_CONFIDENCE_BINARY_VARS
  Edges incident to binary variables found by the Fisher-Z (linear/Gaussian)
  PC run but absent from the KCI (kernel, nonparametric) run are flagged
  low-confidence, since Fisher-Z is misspecified for binary data. This set
  is data-specific and must be revisited if the variable set changes.


4. DIET_VARS
  Within-tier edges among compositional dietary variables are flagged
  "dense_diet_block_uncertainty" because caloric/macro variables are
  near-deterministically related, which destabilizes edge orientation.


5. Recommendation cascade (later rules override earlier ones):
  keep_candidate -> orientation_review_needed (undirected/ambiguous)
  -> domain_review_needed (absent from base graph)
  -> remove_candidate (tier violation; final precedence).
  An edge may satisfy several conditions but receives only one label; all
  triggering reasons are preserved in `recommendation_reason`. Note that a
  tier violation may indicate a wrong *direction* rather than a wrong
  *adjacency* — the manual adjudicator may reverse instead of remove.


Scope limitation: competing edges from reference methods enter the review
universe only when they touch BMI or a treatment node. Edges missed by the
base method that touch neither are never reviewed.
"""


import os
import json
import pandas as pd


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


TREATMENT_NODES = {"Vigorous_Activity", "Total_Calories", "Protein_g", "Carbohydrates_g"}


# ── Heuristic configuration (rationale in module docstring) ──
# Min methods (of 3: base + 2 references) showing an adjacency for the
# "supported_by_multiple_methods" label.
MULTI_METHOD_SUPPORT_MIN = 2
# Min robustness runs (of 6: 3 methods x {extended_primary, core_sensitivity})
# showing an adjacency for the "robust_across_runs" label.
ROBUSTNESS_SUPPORT_MIN = 4
# Binary variables whose Fisher-Z-only edges are flagged low-confidence
# unless corroborated by the KCI (kernel-based) PC run.
LOW_CONFIDENCE_BINARY_VARS = {"Gender", "Vigorous_Activity"}
# Compositional dietary variables; within-block edges receive an
# orientation-uncertainty flag.
DIET_VARS = {"Total_Calories", "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"}


def load_edges(path):
   return pd.read_csv(os.path.join(BASE, path))


def make_pair(a, b):
   return " -- ".join(sorted([a, b]))


def adjacency_set(edf):
   return {tuple(sorted([r["source"], r["target"]])) for _, r in edf.iterrows()}


def get_direction(edf, a, b):
   """Return direction string if directed edge exists between a and b."""
   for _, r in edf.iterrows():
       if r["edge_type"] == "directed":
           if r["source"] == a and r["target"] == b:
               return f"{a} -> {b}"
           if r["source"] == b and r["target"] == a:
               return f"{b} -> {a}"
   return ""


def has_adjacency(edf, a, b):
   pair = tuple(sorted([a, b]))
   return pair in adjacency_set(edf)


METHODS = ["PC", "GES", "DirectLiNGAM"]




def run():
   # ── Load selected method from Phase 4B ──
   selected_json_path = os.path.join(BASE, "outputs/discovery/selected_method.json")
   if not os.path.exists(selected_json_path):
       raise FileNotFoundError(
           f"selected_method.json not found at {selected_json_path}. "
           "Run 5_compare_causal_discovery.py (Phase 4B) first."
       )
   with open(selected_json_path) as f:
       selection = json.load(f)


   selected_method = selection["selected_method"]
   is_override = "override_reason" in selection
   override_reason = selection.get("override_reason", "")


   if is_override:
       print(f"  OVERRIDE: Base graph overridden to {selected_method}. "
             f"Reason: {override_reason}")
   else:
       print(f"  Using auto-selected base graph: {selected_method} (core_primary)")


   # Load selected graph edges (the base graph for adjudication)
   selected_edges_path = os.path.join(BASE, "outputs/discovery/selected_graph_edges.csv")
   if not os.path.exists(selected_edges_path):
       raise FileNotFoundError(
           f"selected_graph_edges.csv not found at {selected_edges_path}. "
           "Run 5_compare_causal_discovery.py (Phase 4B) first."
       )
   base_graph = pd.read_csv(selected_edges_path)


   # Load all edge files for reference
   files = {}
   for m, prefix in [("PC", "pc"), ("GES", "ges"), ("DirectLiNGAM", "directlingam")]:
       for ds in ["core_primary", "extended_primary", "core_sensitivity"]:
           files[(m, ds)] = f"outputs/discovery/{prefix}_{ds}_edges.csv"
   graphs = {k: load_edges(v) for k, v in files.items()}


   # Load forbidden edges and tier spec
   forbidden_df = pd.read_csv(os.path.join(BASE, "outputs/discovery/discovery_forbidden_edges.csv"))
   forbidden_set = {(r["source_variable"], r["target_variable"]) for _, r in forbidden_df.iterrows()}
   tier_df = pd.read_csv(os.path.join(BASE, "outputs/discovery/discovery_tier_specification.csv"))
   tier_map = {r["variable"]: r["tier"] for _, r in tier_df.iterrows()}


   # Load KCI edges
   kci_df = pd.read_csv(os.path.join(BASE, "outputs/discovery/pc_kci_core_primary_edges.csv"))
   kci_adj_set = {tuple(sorted([r["source"], r["target"]])) for _, r in kci_df.iterrows()}


   # Determine reference methods (all methods except the selected one)
   ref_methods = [m for m in METHODS if m != selected_method]
   ref_graphs = {m: graphs[(m, "core_primary")] for m in ref_methods}


   # Build review universe
   # Start with all base-graph edges (from the selected method)
   review_pairs = {}  # pair_key -> base info
   for _, r in base_graph.iterrows():
       pair = make_pair(r["source"], r["target"])
       if pair not in review_pairs:
           review_pairs[pair] = {
               "nodes": tuple(sorted([r["source"], r["target"]])),
               "base_edge_type": r["edge_type"],
               "base_direction": f"{r['source']} -> {r['target']}" if r["edge_type"] == "directed" else f"{r['source']} -- {r['target']}",
               "source": "base_graph"
           }


   # Add competing edges from the REFERENCE methods (never the selected method itself)
   # that involve node pairs absent from the base graph but touching BMI or treatments.
   for method_name, edf in ref_graphs.items():
       for _, r in edf.iterrows():
           pair = make_pair(r["source"], r["target"])
           nodes = tuple(sorted([r["source"], r["target"]]))
           if pair not in review_pairs:
               touches_bmi = "BMI" in nodes
               touches_treatment = bool(set(nodes) & TREATMENT_NODES)
               if touches_bmi or touches_treatment:
                   review_pairs[pair] = {
                       "nodes": nodes,
                       "base_edge_type": "(absent)",
                       "base_direction": "(absent)",
                       "source": f"added_from_{method_name}"
                   }


   # Build worksheet rows
   rows = []
   for pair_key, info in sorted(review_pairs.items()):
       a, b = info["nodes"]


       base_edge_type = info["base_edge_type"]
       base_direction = info["base_direction"]


       # Reference-method support (only methods other than the selected one)
       ref_support = {}
       for m in ref_methods:
           edf = ref_graphs[m]
           ref_support[m] = {
               "adj": "yes" if has_adjacency(edf, a, b) else "no",
               "dir": get_direction(edf, a, b),
           }


       # Robustness support across ALL methods' extended/sensitivity runs
       rob_support = {}
       for m in METHODS:
           rob_support[m] = {
               "ext": "yes" if has_adjacency(graphs[(m, "extended_primary")], a, b) else "no",
               "sens": "yes" if has_adjacency(graphs[(m, "core_sensitivity")], a, b) else "no",
           }


       # Tier violation check
       violates_tier = "no"
       forbidden_base_dir = "no"


       if base_edge_type == "directed":
           parts = base_direction.split(" -> ")
           if len(parts) == 2:
               src, tgt = parts[0].strip(), parts[1].strip()
               if src in tier_map and tgt in tier_map:
                   if tier_map[src] > tier_map[tgt]:
                       violates_tier = "yes"
               if (src, tgt) in forbidden_set:
                   forbidden_base_dir = "yes"
                   violates_tier = "yes"
       elif base_edge_type in ("undirected", "ambiguous"):
           if (a, b) in forbidden_set and (b, a) in forbidden_set:
               violates_tier = "yes"
               forbidden_base_dir = "no"


       # BMI / treatment relevance
       touches_bmi = "yes" if "BMI" in (a, b) else "no"
       touches_treatment = "yes" if (set([a, b]) & TREATMENT_NODES) else "no"


       # Initial recommendation
       recommendation = "keep_candidate"
       reasons = []


       if base_edge_type != "(absent)":
           reasons.append("base_graph_edge")


       if violates_tier == "yes":
           recommendation = "remove_candidate"
           reasons.append("tier_violation")


       if base_edge_type in ("undirected", "ambiguous"):
           recommendation = "orientation_review_needed"
           reasons.append("orientation_conflict")


       if base_edge_type == "(absent)":
           recommendation = "domain_review_needed"
           reasons.append("absent_in_base_graph")


       # Multi-method support: base method + reference methods (no self-counting)
       support_count = int(base_edge_type != "(absent)") + sum(
           1 for m in ref_methods if ref_support[m]["adj"] == "yes"
       )
       if support_count >= MULTI_METHOD_SUPPORT_MIN:
           reasons.append("supported_by_multiple_methods")
       elif support_count == 1 and base_edge_type != "(absent)":
           reasons.append("unsupported_by_references")


       # Robustness across all methods' extended/sensitivity runs
       rob_count = sum(
           (rob_support[m]["ext"] == "yes") + (rob_support[m]["sens"] == "yes")
           for m in METHODS
       )
       if rob_count >= ROBUSTNESS_SUPPORT_MIN:
           reasons.append("robust_across_runs")


       if touches_bmi == "yes":
           reasons.append("touches_BMI")
       if touches_treatment == "yes":
           reasons.append("touches_treatment_node")


       # Flag low confidence for fisherz-only binary-incident edges
       if base_edge_type != "(absent)" and (a in LOW_CONFIDENCE_BINARY_VARS or b in LOW_CONFIDENCE_BINARY_VARS):
           if tuple(sorted([a, b])) not in kci_adj_set:
               reasons.append("low-confidence (fisherz-only binary)")


       # Diet block uncertainty
       if a in DIET_VARS and b in DIET_VARS:
           reasons.append("dense_diet_block_uncertainty")


       # Override: tier violations take precedence
       if violates_tier == "yes":
           recommendation = "remove_candidate"


       row = {
           "node_pair": pair_key,
           "base_method": selected_method,
           "base_edge_type": base_edge_type,
           "base_direction": base_direction,
       }
       for m in ref_methods:
           key = m.lower()
           row[f"{key}_has_adjacency"] = ref_support[m]["adj"]
           row[f"{key}_direction_if_any"] = ref_support[m]["dir"]
       for m in METHODS:
           key = m.lower()
           row[f"{key}_extended_support"] = rob_support[m]["ext"]
           row[f"{key}_sensitivity_support"] = rob_support[m]["sens"]
       row.update({
           "violates_tier_logic": violates_tier,
           "forbidden_edge_in_base_direction": forbidden_base_dir,
           "touches_BMI": touches_bmi,
           "touches_treatment_node": touches_treatment,
           "initial_recommendation": recommendation,
           "recommendation_reason": "; ".join(reasons),
       })
       rows.append(row)


   ws_df = pd.DataFrame(rows)
   ws_df.to_csv(os.path.join(BASE, "outputs/discovery/discovery_adjudication_worksheet.csv"), index=False)
   print(f"Saved discovery_adjudication_worksheet.csv ({len(ws_df)} rows)")


   # Summarize (all computed from the worksheet — no hardcoded findings)
   n_total = len(ws_df)
   n_tier_violation = (ws_df["violates_tier_logic"] == "yes").sum()
   n_orient_review = (ws_df["initial_recommendation"] == "orientation_review_needed").sum()
   n_touches_bmi = (ws_df["touches_BMI"] == "yes").sum()
   n_touches_treatment = (ws_df["touches_treatment_node"] == "yes").sum()
   n_keep = (ws_df["initial_recommendation"] == "keep_candidate").sum()
   n_remove = (ws_df["initial_recommendation"] == "remove_candidate").sum()
   n_domain = (ws_df["initial_recommendation"] == "domain_review_needed").sum()


   bmi_rows = ws_df[ws_df["touches_BMI"] == "yes"]
   treatment_rows = ws_df[ws_df["touches_treatment_node"] == "yes"]
   orient_rows = ws_df[ws_df["initial_recommendation"] == "orientation_review_needed"]
   diet_block_rows = ws_df[ws_df["recommendation_reason"].str.contains("dense_diet_block_uncertainty", na=False)]


   override_notice = ""
   if is_override:
       override_notice = (f"\n\n**OVERRIDE APPLIED:** The base graph was manually overridden to "
                         f"**{selected_method}**. Override reason: _{override_reason}_\n")


   n_directed_base = (base_graph["edge_type"] == "directed").sum() if not base_graph.empty else 0
   n_undirected_base = len(base_graph) - n_directed_base


   md = f"""# Discovery Adjudication Preparation Summary


## Base Graph Selection
The adjudication base graph is **{selected_method} core_primary** ({len(base_graph)} edges: {n_directed_base} directed, {n_undirected_base} undirected/ambiguous).


This method was {"manually overridden" if is_override else "automatically selected"} by Phase 4B comparison scoring (see `selected_method.json` for score breakdown).{override_notice}


All edges in the {selected_method} core_primary output form the starting point for adjudication. Edges from the reference methods ({", ".join(ref_methods)}) were added to the review universe only when they involve BMI or treatment nodes and are absent from the base graph, creating meaningful adjudication conflicts.


To override the selected method, edit `outputs/discovery/selected_method.json`: change `selected_method` and add an `"override_reason"` field, then re-run `6_prepare_adjudication.py`.


## Reference Graphs Used
"""
   method_notes = {
       "PC": " Constraint-based; may return undirected/ambiguous edges within its CPDAG equivalence class.",
       "GES": " GES lacks native background knowledge; constraints applied post-fit only.",
       "DirectLiNGAM": " DirectLiNGAM provides fully directed edges based on non-Gaussianity assumptions.",
   }
   for m in ref_methods:
       ref_edf = ref_graphs[m]
       md += f"- **{m} core_primary** ({len(ref_edf)} edges): Reference for adjacency/directional support.{method_notes.get(m, '')}\n"


   md += f"""
All reference graphs and their robustness variants (extended_primary, core_sensitivity) are used for evidence only. None replaces the {selected_method} base graph.


## Review Universe
- **Total reviewed rows:** {n_total}
- **Base graph ({selected_method}) edges:** {len(base_graph)} (all included)
- **Additional competing edges from reference methods:** {n_total - len(base_graph)} (added because they touch BMI or treatment nodes and are absent from the base graph)


### Recommendation Breakdown
| Recommendation | Count |
|---------------|-------|
| keep_candidate | {n_keep} |
| remove_candidate | {n_remove} |
| orientation_review_needed | {n_orient_review} |
| domain_review_needed | {n_domain} |


## Tier-Violation Review
- **Rows flagged as violating tier logic:** {n_tier_violation}
- These are edges where the base direction goes from a higher-numbered tier to a lower-numbered tier, violating the domain-informed causal ordering. All are recommended as `remove_candidate` (remove, or reverse if domain knowledge supports the reversed direction).


Tier-violating edges in the base graph:
"""
   if n_tier_violation == 0:
       md += "- (none)\n"
   else:
       for _, r in ws_df[ws_df["violates_tier_logic"] == "yes"].iterrows():
           md += f"- `{r['base_direction']}` — {r['recommendation_reason']}\n"


   md += f"""
## BMI-Related Review
- **Rows touching BMI:** {n_touches_bmi}


BMI-adjacent edges in the worksheet:
"""
   for _, r in bmi_rows.iterrows():
       ref_str = ", ".join(
           f"{m}={'adj' if r[f'{m.lower()}_has_adjacency']=='yes' else 'no'}" for m in ref_methods
       )
       md += f"- `{r['node_pair']}`: base={r['base_direction']}, {ref_str}, rec={r['initial_recommendation']}\n"


   md += f"""
## Treatment-Node Review
- **Rows touching treatment nodes:** {n_touches_treatment}
- Treatment nodes: {", ".join(sorted(TREATMENT_NODES))}


Treatment-adjacent edges:
"""
   for _, r in treatment_rows.iterrows():
       md += f"- `{r['node_pair']}`: base={r['base_direction']}, rec={r['initial_recommendation']}\n"


   md += f"""
## Main Areas Requiring manual Adjudication
1. **Tier-violating edges ({n_tier_violation} edges):** Directions conflicting with domain knowledge about temporal/causal precedence.
2. **BMI neighborhood ({n_touches_bmi} edges):** BMI's parent set determines the adjustment sets for all four treatment effects, so its structure must be settled before causal inference.
3. **Diet block ({len(diet_block_rows)} within-tier edges among {", ".join(sorted(DIET_VARS))}):** Allowed by tier constraints, but orientations are uncertain due to compositional dependencies among dietary variables.
4. **Undirected/ambiguous edges ({n_orient_review}):** {"; ".join("`" + r["node_pair"] + "`" for _, r in orient_rows.iterrows()) if n_orient_review else "(none)"}


## Heuristics & Limitations
The `initial_recommendation` and `recommendation_reason` columns are produced by hand-designed heuristics, not calibrated statistics. A manual adjudicator must confirm, reverse, or overrule every row.


- **Multi-method support threshold:** an edge is labeled `supported_by_multiple_methods` when >= {MULTI_METHOD_SUPPORT_MIN} of 3 methods show the adjacency. With only 3 methods, this means "base + any one reference" and should be read as "not method-idiosyncratic", not as strong evidence.
- **Robustness threshold:** `robust_across_runs` requires presence in >= {ROBUSTNESS_SUPPORT_MIN} of 6 robustness runs (3 methods x extended/sensitivity) — a two-thirds majority, chosen by judgment.
- **Low-confidence binary flag:** edges incident to {", ".join(sorted(LOW_CONFIDENCE_BINARY_VARS))} that lack support in the kernel-based KCI run are flagged, because the Fisher-Z test is misspecified for binary variables. This variable set is data-specific.
- **Diet block flag:** within-block edges among {", ".join(sorted(DIET_VARS))} are flagged for orientation uncertainty due to compositional (near-deterministic) dependencies.
- **Recommendation cascade:** rules apply in order keep -> orientation_review -> domain_review -> remove (tier violation takes final precedence). An edge can trigger multiple rules but receives only the last label; all reasons are kept in `recommendation_reason`. A tier violation may indicate a wrong *direction* rather than a wrong *adjacency* — reversal is a valid adjudication outcome.
- **Scope limitation:** reference-method edges enter the review universe only if they touch BMI or a treatment node; edges missed by the base method that touch neither are never reviewed.


## Selection Traceability
- **Selected method:** {selected_method}
- **Selection source:** `outputs/discovery/selected_method.json`
- **Base edge list:** `outputs/discovery/selected_graph_edges.csv`
- **Override applied:** {"Yes — " + override_reason if is_override else "No"}


## Notes
- This worksheet is a preparation artifact for manual-guided adjudication. It does NOT constitute a final DAG.
- No causal inference was performed. No new discovery runs were executed.
- All edges in the worksheet come from at least one of the three discovery methods — no edges were invented.
- The final manual-adjudicated DAG is stored separately in `outputs/discovery/final_adjudicated_dag_edges.csv` and consumed by `src/8_causal_inference.py`.
"""
   with open(os.path.join(BASE, "outputs/discovery/discovery_adjudication_prep_summary.md"), "w") as f:
       f.write(md)
   print("Saved discovery_adjudication_prep_summary.md")


   # Print summary
   print(f"\n=== PHASE 5A SUMMARY ===")
   print(f"Base method: {selected_method} | Reference methods: {', '.join(ref_methods)}")
   print(f"Total reviewed rows: {n_total}")
   print(f"Tier violations: {n_tier_violation}")
   print(f"Orientation review needed: {n_orient_review}")
   print(f"Touching BMI: {n_touches_bmi}")
   print(f"Touching treatment nodes: {n_touches_treatment}")
   print(f"Keep candidates: {n_keep}")
   print(f"Remove candidates: {n_remove}")
   print(f"Domain review needed: {n_domain}")




if __name__ == "__main__":
   run()


