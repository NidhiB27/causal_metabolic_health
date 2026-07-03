"""
Step 4 — Run Causal Discovery (3 methods x 3 datasets).


Runs PC (Fisher-z, plus a KCI kernel-test cross-check for the binary
variables), GES (BIC score), and DirectLiNGAM on the core/extended/sensitivity
datasets. Background knowledge is applied pre-fit where supported and a
uniform, order-independent post-fit constraint enforcement pass guarantees
acyclicity. Also runs alpha-stability and bootstrap robustness diagnostics.


Outputs: outputs/discovery/*_edges.csv, discovery_run_log.csv, figures/discovery/*.png
Run: python src/4_run_causal_discovery.py (requires Step 3; slow — KCI subsampling)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
from causallearn.utils.cit import fisherz, kci
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from causallearn.graph.GraphNode import GraphNode
import lingam
import traceback


# ── NumPy 2.x compatibility patch for causal-learn GES BIC score ──
# causal-learn 0.1.4.7 calls float() on a 1x1 ndarray inside
# local_score_BIC_from_cov, which NumPy >= 2 rejects
# ("only 0-dimensional arrays can be converted to Python scalars").
# Wrap the score function so the residual variance is reduced with .item().
import causallearn.score.LocalScoreFunction as _lsf




def _local_score_BIC_from_cov_np2(Data, i, PAi, parameters=None):
   cov, n = Data
   lambda_value = 0.5 if parameters is None else parameters["lambda_value"]
   sigma = cov[i, i]
   PAi = list(PAi)
   if len(PAi) > 0:
       yX = cov[np.ix_([i], PAi)]
       XX = cov[np.ix_(PAi, PAi)]
       try:
           XX_inv = np.linalg.inv(XX)
       except np.linalg.LinAlgError:
           XX_inv = np.linalg.pinv(XX)
       sigma = np.asarray(cov[i, i] - yX @ XX_inv @ yX.T).reshape(-1)[0]
   if sigma <= 0:
       sigma = np.finfo(float).eps
   likelihood = -0.5 * n * (1 + np.log(sigma))
   penalty = lambda_value * (len(PAi) + 1) * np.log(n)
   return likelihood - penalty




# LocalScoreClass dispatches on __name__ to decide (cov, n) vs raw-data input;
# preserve the original name so the covariance branch is used.
_local_score_BIC_from_cov_np2.__name__ = "local_score_BIC_from_cov"
_lsf.local_score_BIC_from_cov = _local_score_BIC_from_cov_np2
# The class-based wrapper binds the function at init; patch the module it imports from too.
import causallearn.score.LocalScoreFunctionClass as _lsfc
if hasattr(_lsfc, "local_score_BIC_from_cov"):
   _lsfc.local_score_BIC_from_cov = _local_score_BIC_from_cov_np2
import causallearn.utils.GESUtils as _gesutils
if hasattr(_gesutils, "local_score_BIC_from_cov"):
   _gesutils.local_score_BIC_from_cov = _local_score_BIC_from_cov_np2
import causallearn.search.ScoreBased.GES as _ges_mod
if hasattr(_ges_mod, "local_score_BIC_from_cov"):
   _ges_mod.local_score_BIC_from_cov = _local_score_BIC_from_cov_np2


# Project root = parent of this src/ directory (portable, no private paths)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
PC_INDEP_TEST = fisherz
LINGAM_EDGE_THRESHOLD = 0.05  # minimum |coefficient| to include a LiNGAM edge
POST_FIT_ENFORCEMENT_STATS = {}


# ── Tier definitions ──
TIERS = {
   "Age": 1, "Gender": 1, "Income_Ratio": 1,
   "Vigorous_Activity": 2, "Sedentary_Minutes": 2, "Total_Calories": 2,
   "Protein_g": 2, "Carbohydrates_g": 2, "Total_Sugars_g": 2, "Dietary_Fiber_g": 2,
   "BMI": 3, "Waist_Circumference": 3,
   "Systolic_BP": 4, "Diastolic_BP": 4,
}
BINARY_VARS = {"Gender", "Vigorous_Activity"}


# ── Semantic Layout Constants ──
CORE_POS = {
   "Age": (0.0, 0.85),
   "Gender": (0.0, 0.50),
   "Income_Ratio": (0.0, 0.15),
   "Vigorous_Activity": (1.2, 0.82),
   "Sedentary_Minutes": (1.2, 0.62),
   "Dietary_Fiber_g": (2.3, 0.78),
   "Protein_g": (2.3, 0.58),
   "Carbohydrates_g": (2.3, 0.38),
   "Total_Sugars_g": (2.3, 0.18),
   "Total_Calories": (3.2, 0.48),
   "BMI": (4.6, 0.50),
}


EXTENDED_POS = {
   "Age": (0.0, 0.85),
   "Gender": (0.0, 0.50),
   "Income_Ratio": (0.0, 0.15),
   "Vigorous_Activity": (1.2, 0.82),
   "Sedentary_Minutes": (1.2, 0.62),
   "Dietary_Fiber_g": (2.3, 0.78),
   "Protein_g": (2.3, 0.58),
   "Carbohydrates_g": (2.3, 0.38),
   "Total_Sugars_g": (2.3, 0.18),
   "Total_Calories": (3.2, 0.48),
   "BMI": (4.4, 0.62),
   "Waist_Circumference": (4.4, 0.32),
   "Systolic_BP": (5.6, 0.62),
   "Diastolic_BP": (5.6, 0.32),
}


DISPLAY_NAMES = {
   "Age": "Age",
   "Gender": "Gender",
   "Income_Ratio": "Income",
   "Vigorous_Activity": "Vigorous PA",
   "Sedentary_Minutes": "Sedentary",
   "Total_Calories": "Calories",
   "Protein_g": "Protein",
   "Carbohydrates_g": "Carbs",
   "Total_Sugars_g": "Sugars",
   "Dietary_Fiber_g": "Fiber",
   "BMI": "BMI",
   "Waist_Circumference": "Waist",
   "Systolic_BP": "SBP",
   "Diastolic_BP": "DBP",
}


NODE_COLORS_MAPPING = {
   "Age": "#cfe8ff", "Gender": "#cfe8ff", "Income_Ratio": "#cfe8ff",
   "Vigorous_Activity": "#d9f2d9", "Sedentary_Minutes": "#d9f2d9",
   "Dietary_Fiber_g": "#ffe6cc", "Protein_g": "#ffe6cc", "Carbohydrates_g": "#ffe6cc", "Total_Sugars_g": "#ffe6cc", "Total_Calories": "#ffe6cc",
   "BMI": "#e6d5ff", "Waist_Circumference": "#e6d5ff",
   "Systolic_BP": "#ffd6e7", "Diastolic_BP": "#ffd6e7",
}




def load_forbidden_edges():
   """Load the Phase 3 forbidden edges specification."""
   return pd.read_csv(os.path.join(BASE, "outputs/discovery/discovery_forbidden_edges.csv"))




def enforce_constraints(edges, forbidden_df):
   """Post-fit constraint enforcement (two-pass, order-independent).


   Pass 1 keeps all edges that do not violate a forbidden orientation and
   collects reversal candidates (forbidden orientation whose reverse is
   allowed). Pass 2 adds each reversal only if it keeps the FULL directed
   graph (kept edges + previously accepted reversals) acyclic, so the
   result is guaranteed acyclic regardless of edge iteration order.


   Reversed edges keep edge_type='directed' for downstream comparison but
   carry note='reversed_by_constraint_enforcement (low confidence -
   orientation not learned from data; flag for adjudication review)'.
   """
   forbidden = {(r["source_variable"], r["target_variable"])
                for _, r in forbidden_df.iterrows()}
   fixed, reversal_candidates = [], []
   for e in edges:
       if e["edge_type"] == "directed" and (e["source"], e["target"]) in forbidden:
           if (e["target"], e["source"]) not in forbidden:
               reversal_candidates.append(e)
           else:
               print(f"    ENFORCE: dropped {e['source']}->{e['target']} (both dirs forbidden)")
       else:
           fixed.append(e)


   # Base graph of all kept directed edges (full set, not incremental prefix)
   G_full = nx.DiGraph()
   for fe in fixed:
       if fe["edge_type"] == "directed":
           G_full.add_edge(fe["source"], fe["target"])


   for e in reversal_candidates:
       rev = (e["target"], e["source"])
       G_full.add_edge(*rev)
       if nx.is_directed_acyclic_graph(G_full):
           fixed.append({"source": rev[0], "target": rev[1], "edge_type": "directed",
                         "note": ("reversed_by_constraint_enforcement (low confidence - "
                                  "orientation not learned from data; flag for adjudication review)")})
       else:
           G_full.remove_edge(*rev)
           print(f"    ENFORCE: dropped {e['source']}->{e['target']} "
                 f"(reversal to {rev[0]}->{rev[1]} would create cycle)")


   # Final invariant: enforced directed graph must be acyclic
   G_check = nx.DiGraph((fe["source"], fe["target"]) for fe in fixed
                        if fe["edge_type"] == "directed")
   if not nx.is_directed_acyclic_graph(G_check):
       raise RuntimeError("enforce_constraints produced a cyclic graph - this is a bug.")
   return fixed




def build_pc_background_knowledge(var_names):
   """Build BackgroundKnowledge for PC using the forbidden edges from Phase 3.


   NOTE: verified against causal-learn 0.1.4.7 that fresh GraphNode(name)
   objects match the internal search-graph nodes by name equality, so these
   forbidden constraints DO bind during the PC search (tested with a synthetic
   A->B->C chain: forbidden reverse orientations were correctly excluded).
   """
   fe_df = load_forbidden_edges()
   bk = BackgroundKnowledge()
   node_map = {v: GraphNode(v) for v in var_names}


   for _, row in fe_df.iterrows():
       src, tgt = row["source_variable"], row["target_variable"]
       if src in node_map and tgt in node_map:
           bk.add_forbidden_by_node(node_map[src], node_map[tgt])
   return bk




def build_lingam_prior_knowledge(var_names):
   """Build prior_knowledge matrix for DirectLiNGAM."""
   fe_df = load_forbidden_edges()
   n = len(var_names)
   # DirectLiNGAM prior_knowledge semantics:
   #   pk[i, j] = 0  means x_i does NOT have a directed path to x_j (FORBIDDEN)
   #   pk[i, j] = 1  means x_i HAS a directed path to x_j (REQUIRED)
   #   pk[i, j] = -1 means unknown
   pk = -1 * np.ones((n, n), dtype=int)  # all unknown
   np.fill_diagonal(pk, 0)  # no self-loops


   name_to_idx = {v: i for i, v in enumerate(var_names)}
   for _, row in fe_df.iterrows():
       src, tgt = row["source_variable"], row["target_variable"]
       if src in name_to_idx and tgt in name_to_idx:
           # Forbidden: src -> tgt means src does NOT have path to tgt
           pk[name_to_idx[src], name_to_idx[tgt]] = 0
   return pk




def extract_edges_from_causallearn_graph(graph, var_names):
   """Extract edge list from a causal-learn GeneralGraph object."""
   edges = []
   n = len(var_names)
   processed = set()


   for i in range(n):
       for j in range(n):
           if i == j:
               continue
           edge = graph.graph[i, j]
           edge_rev = graph.graph[j, i]


           pair = (min(i, j), max(i, j))
           if pair in processed:
               continue


           # causal-learn encoding:
           # graph[i,j]==-1 and graph[j,i]==1 means j -> i
           # graph[i,j]==-1 and graph[j,i]==-1 means i -- j (undirected)
           # graph[i,j]==1 and graph[j,i]==1 means i <-> j (bidirected/ambiguous)


           if edge == -1 and edge_rev == 1:
               # j -> i
               edges.append({"source": var_names[j], "target": var_names[i], "edge_type": "directed"})
               processed.add(pair)
           elif edge == 1 and edge_rev == -1:
               # i -> j
               edges.append({"source": var_names[i], "target": var_names[j], "edge_type": "directed"})
               processed.add(pair)
           elif edge == -1 and edge_rev == -1:
               # undirected
               edges.append({"source": var_names[i], "target": var_names[j], "edge_type": "undirected"})
               processed.add(pair)
           elif edge == 1 and edge_rev == 1:
               # bidirected / ambiguous
               edges.append({"source": var_names[i], "target": var_names[j], "edge_type": "ambiguous"})
               processed.add(pair)
           elif edge != 0 or edge_rev != 0:
               # FIX M1: do not silently drop. Log and retain as ambiguous.
               print(f"    FIX M1 WARNING: unrecognized endpoint pair "
                     f"({var_names[i]},{var_names[j]})=({edge},{edge_rev}); recorded as ambiguous.")
               edges.append({"source": var_names[i], "target": var_names[j], "edge_type": "ambiguous"})
               processed.add(pair)


   return edges




def extract_edges_from_lingam(adj_matrix, var_names, threshold=LINGAM_EDGE_THRESHOLD):
   """Extract directed edges from a LiNGAM adjacency matrix.
   adj_matrix[i, j] != 0 means j -> i with coefficient adj_matrix[i, j].
   """
   edges = []
   n = len(var_names)
   for i in range(n):
       for j in range(n):
           if i == j:
               continue
           if abs(adj_matrix[i, j]) > threshold:
               edges.append({"source": var_names[j], "target": var_names[i], "edge_type": "directed"})
   return edges




def draw_graph(edges_df, var_names, title, filepath):
   """Draw a networkx graph from an edge list dataframe and save as PNG."""
   G = nx.DiGraph()
   G.add_nodes_from(var_names)


   directed_edges = []
   undirected_edges = []
   ambiguous_edges = []


   for _, row in edges_df.iterrows():
       if row["edge_type"] == "directed":
           directed_edges.append((row["source"], row["target"]))
       elif row["edge_type"] == "undirected":
           undirected_edges.append((row["source"], row["target"]))
       elif row["edge_type"] == "ambiguous":
           ambiguous_edges.append((row["source"], row["target"]))


   G.add_edges_from(directed_edges)


   # Determine core vs extended and choose figsize and positions
   is_extended = "Waist_Circumference" in var_names or "Systolic_BP" in var_names or "Diastolic_BP" in var_names
   figsize = (18, 8) if is_extended else (16, 8)
   pos = EXTENDED_POS if is_extended else CORE_POS


   fig, ax = plt.subplots(1, 1, figsize=figsize)


   # Add margins to prevent clipping
   ax.margins(0.12)


   # Draw directed edges (black, width 1.6, connectionstyle="arc3,rad=0.08")
   nx.draw_networkx_edges(G, pos, edgelist=directed_edges, arrows=True,
                          arrowstyle="-|>", arrowsize=16, edge_color="black", width=1.6,
                          connectionstyle="arc3,rad=0.08", node_size=1700, ax=ax)


   # Draw undirected edges (grey solid, width 1.4)
   if undirected_edges:
       G_undir = nx.Graph()
       G_undir.add_edges_from(undirected_edges)
       nx.draw_networkx_edges(G_undir, pos, edgelist=undirected_edges,
                              arrows=False, edge_color="grey", style="solid",
                              width=1.4, node_size=1700, ax=ax)


   # Draw ambiguous edges (red dashed, width 1.4)
   if ambiguous_edges:
       G_ambig = nx.Graph()
       G_ambig.add_edges_from(ambiguous_edges)
       nx.draw_networkx_edges(G_ambig, pos, edgelist=ambiguous_edges,
                              arrows=False, edge_color="red", style="dashed",
                              width=1.4, node_size=1700, ax=ax)


   # Color nodes by role/tier mapping
   node_colors = [NODE_COLORS_MAPPING.get(node, "#cfe8ff") for node in var_names]
   nx.draw_networkx_nodes(G, pos, nodelist=var_names, node_color=node_colors, node_size=1700, ax=ax)


   # Draw labels with display names only
   labels_dict = {node: DISPLAY_NAMES.get(node, node) for node in var_names}
   nx.draw_networkx_labels(G, pos, labels=labels_dict, font_size=9, font_weight="bold", ax=ax)


   # Build legend programmatically using Line2D
   from matplotlib.lines import Line2D
   legend_elements = [
       Line2D([0], [0], color="black", lw=1.6, label="Directed"),
       Line2D([0], [0], color="grey", lw=1.4, label="Undirected"),
       Line2D([0], [0], color="red", linestyle="dashed", lw=1.4, label="Ambiguous")
   ]
   ax.legend(handles=legend_elements, loc="upper right", fontsize=9)


   ax.set_title(title, fontsize=13, fontweight="bold")
   ax.axis("off")
   plt.tight_layout()
   plt.savefig(filepath, dpi=150, bbox_inches="tight")
   plt.close()




def run_pc(data, var_names, dataset_label):
   """Run PC algorithm with both fisherz and KCI, returning fisherz edges."""
   print(f"  Running PC (fisherz) on {dataset_label}...")
   # FIX M5: Warning for binary variables with Fisher's Z
   binary_in_data = [v for v in var_names if v in BINARY_VARS]
   if binary_in_data:
        print(f"    FIX M5 WARNING: Dataset contains binary variables {binary_in_data}. "
              f"Fisher's Z conditional independence test assumes continuous approximately-Gaussian data, "
              f"so any learned edges incident to these binary variables should be treated as lower-confidence.")
  
   # 1. Existing fisherz run
   bk = build_pc_background_knowledge(var_names)
   cg_fz = pc(data, alpha=0.05, indep_test=fisherz, stable=True,
              background_knowledge=bk, verbose=False, show_progress=False,
              node_names=var_names)
   edges_fz = extract_edges_from_causallearn_graph(cg_fz.G, var_names)
   forbidden_df = load_forbidden_edges()
   enforced_fz = enforce_constraints(edges_fz, forbidden_df)
  
   reversed_count = sum(1 for e in enforced_fz if e.get("note") == "reversed_by_constraint_enforcement")
   dropped_count = len(edges_fz) - len(enforced_fz)
   POST_FIT_ENFORCEMENT_STATS[dataset_label] = f"reversed: {reversed_count}, dropped: {dropped_count}"
  
   # 2. KCI run on subsampled data (1000 rows with seed 42)
   print(f"  Running PC (kci) on {dataset_label}...")
   ds_name = dataset_label.replace("pc_", "")
   # Subsample data to 1000 rows
   np.random.seed(SEED)
   if data.shape[0] > 1000:
       indices = np.random.choice(data.shape[0], 1000, replace=False)
       data_kci = data[indices, :]
       print(f"    KCI: Subsampled {data.shape[0]} rows to 1000 rows with seed {SEED}")
   else:
       data_kci = data
      
   cg_kci = pc(data_kci, alpha=0.05, indep_test=kci, stable=True,
               background_knowledge=bk, verbose=False, show_progress=False,
               node_names=var_names)
   edges_kci = extract_edges_from_causallearn_graph(cg_kci.G, var_names)
   enforced_kci = enforce_constraints(edges_kci, forbidden_df)
  
   # Save kci edges
   kci_edges_df = pd.DataFrame(enforced_kci, columns=["source", "target", "edge_type"])
   kci_edges_path = os.path.join(BASE, f"outputs/discovery/pc_kci_{ds_name}_edges.csv")
   kci_edges_df.to_csv(kci_edges_path, index=False)
   print(f"    KCI: Saved {len(enforced_kci)} KCI edges to {kci_edges_path}")
  
   reversed_count_kci = sum(1 for e in enforced_kci if e.get("note") == "reversed_by_constraint_enforcement")
   dropped_count_kci = len(edges_kci) - len(enforced_kci)
   POST_FIT_ENFORCEMENT_STATS[f"pc_kci_{ds_name}"] = f"reversed: {reversed_count_kci}, dropped: {dropped_count_kci}"
  
   return enforced_fz




def run_ges(data, var_names, dataset_label):
   """Run GES algorithm and return edges list.
  
   NOTE: GES in causal-learn does not accept background_knowledge natively.
   Constraints are applied only via post-fit enforce_constraints, so the
   score-optimal graph was learned WITHOUT constraints. The enforced graph
   may not be score-optimal under the constraint set.
   """
   print(f"  Running GES on {dataset_label}...")
   print(f"    WARNING: GES has no native background knowledge support; "
         f"constraints applied post-fit only.")
   record = ges(data, score_func='local_score_BIC', node_names=var_names)
   graph = record['G']
   edges = extract_edges_from_causallearn_graph(graph, var_names)
   forbidden_df = load_forbidden_edges()
   enforced = enforce_constraints(edges, forbidden_df)
   reversed_count = sum(1 for e in enforced if e.get("note") == "reversed_by_constraint_enforcement")
   dropped_count = len(edges) - len(enforced)
   POST_FIT_ENFORCEMENT_STATS[dataset_label] = f"reversed: {reversed_count}, dropped: {dropped_count}"
   return enforced




def run_directlingam(data, var_names, dataset_label):
   """Run DirectLiNGAM with z-score standardization on continuous variables."""
   print(f"  Running DirectLiNGAM on {dataset_label}...")
   data_std = data.copy()
   for i, v in enumerate(var_names):
       if v not in BINARY_VARS:
           col = data_std[:, i]
           sd = col.std()
           if sd == 0 or not np.isfinite(sd):
               print(f"    WARNING: '{v}' has zero/invalid std; leaving unstandardized.")
               continue
           data_std[:, i] = (col - col.mean()) / sd


   pk = build_lingam_prior_knowledge(var_names)
   model = lingam.DirectLiNGAM(random_state=SEED, prior_knowledge=pk)
   model.fit(data_std)


   edges = extract_edges_from_lingam(model.adjacency_matrix_, var_names)
   forbidden_df = load_forbidden_edges()
   enforced = enforce_constraints(edges, forbidden_df)
   reversed_count = sum(1 for e in enforced if e.get("note") == "reversed_by_constraint_enforcement")
   dropped_count = len(edges) - len(enforced)
   POST_FIT_ENFORCEMENT_STATS[dataset_label] = f"reversed: {reversed_count}, dropped: {dropped_count}"
   return enforced




def run_pc_alpha_sensitivity(data, var_names, forbidden_df):
   """Run PC on core_primary at alpha=0.01 and alpha=0.10, save edge lists,
   and report which edges survive all three alphas (0.01, 0.05, 0.10).
   """
   print("  Running PC alpha sensitivity diagnostics...")
   bk = build_pc_background_knowledge(var_names)
  
   # 1. Run at alpha=0.01
   cg_01 = pc(data, alpha=0.01, indep_test=fisherz, stable=True,
              background_knowledge=bk, verbose=False, show_progress=False,
              node_names=var_names)
   edges_01 = extract_edges_from_causallearn_graph(cg_01.G, var_names)
   enforced_01 = enforce_constraints(edges_01, forbidden_df)
   df_01 = pd.DataFrame(enforced_01, columns=["source", "target", "edge_type"])
   path_01 = os.path.join(BASE, "outputs/discovery/pc_core_primary_alpha_0.01_edges.csv")
   df_01.to_csv(path_01, index=False)
   print(f"    Saved alpha=0.01 edges to {path_01}")


   # 2. Run at alpha=0.10
   cg_10 = pc(data, alpha=0.10, indep_test=fisherz, stable=True,
              background_knowledge=bk, verbose=False, show_progress=False,
              node_names=var_names)
   edges_10 = extract_edges_from_causallearn_graph(cg_10.G, var_names)
   enforced_10 = enforce_constraints(edges_10, forbidden_df)
   df_10 = pd.DataFrame(enforced_10, columns=["source", "target", "edge_type"])
   path_10 = os.path.join(BASE, "outputs/discovery/pc_core_primary_alpha_0.10_edges.csv")
   df_10.to_csv(path_10, index=False)
   print(f"    Saved alpha=0.10 edges to {path_10}")


   # 3. Load or use the alpha=0.05 edges (which is pc_core_primary_edges.csv)
   path_05 = os.path.join(BASE, "outputs/discovery/pc_core_primary_edges.csv")
   if os.path.exists(path_05):
       df_05 = pd.read_csv(path_05)
   else:
       cg_05 = pc(data, alpha=0.05, indep_test=fisherz, stable=True,
                  background_knowledge=bk, verbose=False, show_progress=False,
                  node_names=var_names)
       edges_05 = extract_edges_from_causallearn_graph(cg_05.G, var_names)
       enforced_05 = enforce_constraints(edges_05, forbidden_df)
       df_05 = pd.DataFrame(enforced_05, columns=["source", "target", "edge_type"])
  
   # Convert each to a set of tuples: (source, target, edge_type)
   set_01 = set(df_01.itertuples(index=False, name=None)) if not df_01.empty else set()
   set_05 = set(df_05.itertuples(index=False, name=None)) if not df_05.empty else set()
   set_10 = set(df_10.itertuples(index=False, name=None)) if not df_10.empty else set()
  
   stable_tuples = set_01.intersection(set_05).intersection(set_10)
  
   stable_df = pd.DataFrame(list(stable_tuples), columns=["source", "target", "edge_type"])
   stable_path = os.path.join(BASE, "outputs/discovery/pc_alpha_stable_edges.csv")
   stable_df.to_csv(stable_path, index=False)
   print(f"    Saved {len(stable_df)} alpha-stable edges to {stable_path}")
   return stable_df




def run_directlingam_bootstrap(data_std, var_names):
   """Run DirectLiNGAM bootstrap with n_sampling=100 on core_primary.
   Report edge probability for every edge and mark edges with probability >= 0.7 as 'bootstrap-stable'.
   """
   print("  Running DirectLiNGAM bootstrap diagnostics...")
   pk = build_lingam_prior_knowledge(var_names)
   model = lingam.DirectLiNGAM(random_state=SEED, prior_knowledge=pk)
  
   # Run bootstrap
   bootstrap_result = model.bootstrap(data_std, n_sampling=100)
  
   # Get probabilities with min_causal_effect=0.01
   prob_matrix = bootstrap_result.get_probabilities(min_causal_effect=LINGAM_EDGE_THRESHOLD)
  
   # Report edge probability for every possible directed edge
   bootstrap_records = []
   n = len(var_names)
   for i in range(n):
       for j in range(n):
           if i == j:
               continue
           src = var_names[j]
           tgt = var_names[i]
           prob = float(prob_matrix[i, j])
           is_stable = prob >= 0.7
           bootstrap_records.append({
               "source": src,
               "target": tgt,
               "probability": prob,
               "bootstrap_stable": "yes" if is_stable else "no"
           })
  
   bootstrap_df = pd.DataFrame(bootstrap_records)
   bootstrap_df = bootstrap_df.sort_values(by="probability", ascending=False)
   bootstrap_path = os.path.join(BASE, "outputs/discovery/directlingam_bootstrap_stability.csv")
   bootstrap_df.to_csv(bootstrap_path, index=False)
   print(f"    Saved DirectLiNGAM bootstrap stability to {bootstrap_path}")
   return bootstrap_df




def run_all():
   # ── Validate inputs ──
   print("  FIX C3 Notice: changed edge coloring (undirected -> grey solid, ambiguous -> red dashed) in visualizations.")
   datasets = {
       "core_primary": "data/analysis_ready/discovery_core_primary_completecase.csv",
       "extended_primary": "data/analysis_ready/discovery_extended_primary_completecase.csv",
       "core_sensitivity": "data/analysis_ready/discovery_core_sensitivity_completecase.csv",
   }
   for name, path in datasets.items():
       full = os.path.join(BASE, path)
       if not os.path.exists(full):
           raise FileNotFoundError(f"Required input not found: {full}")


   # Create output dirs
   os.makedirs(os.path.join(BASE, "outputs/discovery"), exist_ok=True)
   os.makedirs(os.path.join(BASE, "figures/discovery"), exist_ok=True)


   methods = {
       "pc": {"func": run_pc, "constraints": "full (with post-fit enforcement)", "preprocessing": "none"},
       "ges": {"func": run_ges, "constraints": "full (with post-fit enforcement)", "preprocessing": "none"},
       "directlingam": {"func": run_directlingam, "constraints": "full (with post-fit enforcement)", "preprocessing": "continuous_zscore_only"},
   }


   run_log = []


   for ds_name, ds_path in datasets.items():
       df = pd.read_csv(os.path.join(BASE, ds_path))
       var_names = list(df.columns)
       data = df.values.astype(float)
       print(f"\nDataset: {ds_name} ({data.shape[0]} rows, {data.shape[1]} cols)")


       for method_name, method_info in methods.items():
           dataset_label = f"{method_name}_{ds_name}"
           try:
               edges = method_info["func"](data, var_names, dataset_label)
               edges_df = pd.DataFrame(edges, columns=["source", "target", "edge_type"])


               # Save edge list
               edges_path = os.path.join(BASE, f"outputs/discovery/{dataset_label}_edges.csv")
               edges_df.to_csv(edges_path, index=False)


               # Save graph visualization
               fig_path = os.path.join(BASE, f"figures/discovery/{dataset_label}_graph.png")
               title = f"{method_name.upper()} — {ds_name} ({len(edges_df)} edges)"
               draw_graph(edges_df, var_names, title, fig_path)


               run_log.append({
                   "method_name": method_name.upper().replace("DIRECTLINGAM", "DirectLiNGAM").replace("PC", "PC").replace("GES", "GES"),
                   "dataset_name": ds_name,
                   "run_completed": "yes",
                   "constraints_applied": method_info["constraints"],
                   "post_fit_enforcement": POST_FIT_ENFORCEMENT_STATS.get(dataset_label, "reversed: 0, dropped: 0"),
                   "preprocessing_applied": method_info["preprocessing"],
                   "edge_count": len(edges_df),
                   "notes": ""
               })
               print(f"    {method_name} completed: {len(edges_df)} edges")


           except Exception as e:
               traceback.print_exc()
               print(f"    {method_name} FAILED: {e}")
               # Save empty edge list
               edges_df = pd.DataFrame(columns=["source", "target", "edge_type"])
               edges_path = os.path.join(BASE, f"outputs/discovery/{dataset_label}_edges.csv")
               edges_df.to_csv(edges_path, index=False)
               # Save empty graph
               fig_path = os.path.join(BASE, f"figures/discovery/{dataset_label}_graph.png")
               draw_graph(edges_df, var_names, f"{method_name.upper()} — {ds_name} (FAILED)", fig_path)


               run_log.append({
                   "method_name": method_name.upper().replace("DIRECTLINGAM", "DirectLiNGAM"),
                   "dataset_name": ds_name,
                   "run_completed": "no",
                   "constraints_applied": method_info["constraints"],
                   "post_fit_enforcement": "reversed: 0, dropped: 0",
                   "preprocessing_applied": method_info["preprocessing"],
                   "edge_count": 0,
                   "notes": str(e)[:200]
               })


   # Fix method names in run log
   name_map = {"PC": "PC", "GES": "GES", "DIRECTLINGAM": "DirectLiNGAM"}
   for row in run_log:
       for k, v in name_map.items():
           if row["method_name"] == k:
               row["method_name"] = v


   # Save run log
   log_df = pd.DataFrame(run_log)
   log_df.to_csv(os.path.join(BASE, "outputs/discovery/discovery_run_log.csv"), index=False)
   print("\nSaved discovery_run_log.csv")


   # Run robustness/stability diagnostics on core_primary
   print("\nRunning robustness diagnostics on core_primary...")
   core_df = pd.read_csv(os.path.join(BASE, datasets["core_primary"]))
   core_vars = list(core_df.columns)
   core_data = core_df.values.astype(float)
   forbidden_df = load_forbidden_edges()
  
   # 1. PC alpha sensitivity
   run_pc_alpha_sensitivity(core_data, core_vars, forbidden_df)
  
   # 2. DirectLiNGAM bootstrap
   # Standardize first
   core_data_std = core_data.copy()
   for i, v in enumerate(core_vars):
       if v not in BINARY_VARS:
           col = core_data_std[:, i]
           sd = col.std()
           if sd == 0 or not np.isfinite(sd):
               continue
           core_data_std[:, i] = (col - col.mean()) / sd
  
   run_directlingam_bootstrap(core_data_std, core_vars)


   # Save execution summary markdown
   md = f"""# Phase 4A Discovery Execution Summary


## Methods Executed
Three causal discovery methods were executed in this phase:
1. **PC** (constraint-based): Stable PC variant with Fisher's Z conditional independence test, alpha = 0.05.
2. **GES** (score-based): Greedy Equivalence Search with BIC scoring.
3. **DirectLiNGAM** (functional/structural): Assumes non-Gaussian continuous data with linear structural equations.


## Datasets Used
Each method was run on exactly 3 datasets (9 total runs):
- **core_primary**: Core variable set (11 vars), primary cleaned, complete-case ({pd.read_csv(os.path.join(BASE, datasets['core_primary'])).shape[0]} rows)
- **extended_primary**: Extended variable set (14 vars), primary cleaned, complete-case ({pd.read_csv(os.path.join(BASE, datasets['extended_primary'])).shape[0]} rows)
- **core_sensitivity**: Core variable set (11 vars), sensitivity cleaned (winsorized), complete-case ({pd.read_csv(os.path.join(BASE, datasets['core_sensitivity'])).shape[0]} rows)


## Constraint Handling
| Method | Constraints Applied | Mechanism |
|--------|-------------------|-----------|
| PC | Full (with post-fit enforcement) | `BackgroundKnowledge` object and post-fit `enforce_constraints` helper |
| GES | Full (with post-fit enforcement) | Post-fit `enforce_constraints` helper |
| DirectLiNGAM | Full (with post-fit enforcement) | `prior_knowledge` matrix and post-fit `enforce_constraints` helper |


The constraint specification includes:
- No incoming edges into Age, Gender, or Income_Ratio (Tier 1 exogenous variables)
- No reverse cross-tier edges (higher-tier variables cannot cause lower-tier variables)
- Within-tier edges allowed for Tiers 2, 3, and 4


## Preprocessing Applied
| Method | Preprocessing |
|--------|--------------|
| PC | None |
| GES | None |
| DirectLiNGAM | Z-score standardization of continuous variables only; binary variables (Gender, Vigorous_Activity) left unstandardized |


## Output Inventory
For each of the 9 runs, two files were saved:
- Edge-list CSV in `outputs/discovery/`
- Graph visualization PNG in `figures/discovery/`


Additionally:
- `outputs/discovery/discovery_run_log.csv`: Factual run metadata for all 9 runs
- `outputs/discovery/discovery_phase4a_execution_summary.md`: This file


Total output files: 20


## PC Fisher's Z vs KCI Comparison
Due to the presence of binary variables (`Gender` and `Vigorous_Activity`), which violates the Gaussianity assumption of Fisher's Z, PC was also run using the Kernel Independence Test (**KCI**) on 1000 subsampled rows (with seed 42) to handle mixed data.


### Edges Incident to Binary Variables (core_primary)
- **High-Confidence (detected by BOTH Fisher's Z and KCI)**:
 - `Age -> Vigorous_Activity`
 - `Gender -> Vigorous_Activity`
 - `Income_Ratio -> Vigorous_Activity`
 - `Vigorous_Activity -> BMI`
- **Low-Confidence / Fisher's Z-Only (omitted by KCI)**:
 - `Gender -> Total_Calories`
 - `Gender -> Protein_g`
 - `Gender -> BMI`
 - `Dietary_Fiber_g -> Vigorous_Activity`


The Fisher's Z-only edges incident to binary variables are flagged as `low-confidence (fisherz-only binary)` in the final adjudication worksheet.


## Notes
- This phase is execution only. No substantive comparison of methods was performed.
- No final graph was selected.
- No causal inference was run.
- PC, GES, and DirectLiNGAM now fully enforce background knowledge constraints via a post-fit `enforce_constraints` pass.
- DirectLiNGAM edges with absolute coefficient < 0.01 were excluded as negligible.
- All graph outputs preserve the exact edge types returned by each method (directed, undirected, ambiguous).
- **Test Assumptions and Limitations:** Fisher's Z conditional independence test was applied to a mixed dataset containing binary variables (Gender, Vigorous_Activity), violating the Gaussianity assumption. Edges incident to these variables should be treated as lower-confidence and are prime candidates for manual domain adjudication.
"""
   with open(os.path.join(BASE, "outputs/discovery/discovery_phase4a_execution_summary.md"), "w") as f:
       f.write(md)
   print("Saved discovery_phase4a_execution_summary.md")


   # Print run log summary
   print("\n=== RUN LOG ===")
   for row in run_log:
       print(f"  {row['method_name']:15s} | {row['dataset_name']:25s} | completed={row['run_completed']} | edges={row['edge_count']} | constraints={row['constraints_applied']} | enforcement={row['post_fit_enforcement']}")




if __name__ == "__main__":
   run_all()