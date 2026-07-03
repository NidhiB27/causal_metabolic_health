# -*- coding: utf-8 -*-
"""
Step 7 — Visualize the Final Adjudicated DAG (publication figure).


Loads the final adjudicated DAG from outputs/discovery/final_adjudicated_dag_edges.csv
(the SINGLE SOURCE OF TRUTH also consumed by src/8_causal_inference.py) and renders
a publication-style figure. No edges are hardcoded here.
"""


import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# Project root = parent of this src/ directory (portable, no private paths)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAG_PATH = os.path.join(BASE_DIR, "outputs/discovery/final_adjudicated_dag_edges.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "figures/inference/final_adjudicated_dag_publication.png")


os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)


# ── 1. Load Graph from the adjudicated edge list (fail loudly if missing) ──
if not os.path.exists(DAG_PATH):
   raise FileNotFoundError(f"final_adjudicated_dag_edges.csv not found at {DAG_PATH}")


edges_df = pd.read_csv(DAG_PATH)
FINAL_EDGES = [tuple(x) for x in edges_df[["source", "target"]].itertuples(index=False)]


G = nx.DiGraph()
G.add_edges_from(FINAL_EDGES)
if not nx.is_directed_acyclic_graph(G):
   raise ValueError("Adjudicated edge list contains a cycle; refusing to plot as a DAG.")


NODES = [
   "Age", "Gender", "Income_Ratio",
   "Vigorous_Activity", "Sedentary_Minutes",
   "Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g", "Total_Calories",
   "BMI",
]
unknown = set(G.nodes()) - set(NODES)
if unknown:
   raise ValueError(f"Edge list contains nodes without layout positions: {unknown}")
G.add_nodes_from(NODES)


# ── 2. Coordinate Layout ──
POS = {
   # Tier 1: background
   "Age": (0.0, 0.82),
   "Gender": (0.0, 0.50),
   "Income_Ratio": (0.0, 0.18),
   # Tier 2a: behavior
   "Vigorous_Activity": (1.6, 0.76),
   "Sedentary_Minutes": (1.6, 0.34),
   # Tier 2b: diet composition
   "Protein_g": (3.1, 0.79),
   "Carbohydrates_g": (3.1, 0.59),
   "Total_Sugars_g": (3.1, 0.39),
   "Dietary_Fiber_g": (3.1, 0.19),
   # Tier 2c: calories
   "Total_Calories": (4.75, 0.49),
   # Outcome
   "BMI": (6.5, 0.49),
}


LABELS = {
   "Age": "Age",
   "Gender": "Gender",
   "Income_Ratio": "Income",
   "Vigorous_Activity": "Vigorous PA",
   "Sedentary_Minutes": "Sedentary",
   "Protein_g": "Protein",
   "Carbohydrates_g": "Carbohydrates",
   "Total_Sugars_g": "Sugars",
   "Dietary_Fiber_g": "Fiber",
   "Total_Calories": "Total Calories",
   "BMI": "BMI",
}


node_colors = {
   "Age": "#cfe8ff", "Gender": "#cfe8ff", "Income_Ratio": "#cfe8ff",       # Background
   "Vigorous_Activity": "#d9f2d9", "Sedentary_Minutes": "#d9f2d9",         # Behavior
   "Protein_g": "#ffe6cc", "Carbohydrates_g": "#ffe6cc",
   "Total_Sugars_g": "#ffe6cc", "Dietary_Fiber_g": "#ffe6cc",              # Diet
   "Total_Calories": "#ffd27f",                                            # Calories
   "BMI": "#f4a300",                                                       # Outcome
}


BACKGROUND = {"Age", "Gender", "Income_Ratio"}
DIET = {"Protein_g", "Carbohydrates_g", "Total_Sugars_g", "Dietary_Fiber_g"}


fig, ax = plt.subplots(figsize=(14, 7), facecolor="white")


# ── 3. Draw Nodes & Labels ──
for node in NODES:
   nx.draw_networkx_nodes(
       G, pos=POS, nodelist=[node],
       node_color=node_colors[node],
       node_size=2000,
       edgecolors="#4d4d4d",
       linewidths=1.2,
       ax=ax,
   )
nx.draw_networkx_labels(G, pos=POS, labels=LABELS, font_size=9.0,
                       font_weight="bold", font_color="#1a1a1a", ax=ax)


# ── 4. Classify edges dynamically for visual hierarchy ──
edges_into_bmi = [(s, t) for s, t in FINAL_EDGES if t == "BMI" and s not in BACKGROUND]
bg_to_bmi = [(s, t) for s, t in FINAL_EDGES if t == "BMI" and s in BACKGROUND]
into_calories = [(s, t) for s, t in FINAL_EDGES if t == "Total_Calories" and s in DIET]
bg_edges = [(s, t) for s, t in FINAL_EDGES if s in BACKGROUND and t != "BMI"]
other_edges = [e for e in FINAL_EDGES
              if e not in edges_into_bmi and e not in bg_to_bmi
              and e not in into_calories and e not in bg_edges]




def draw_edge_batch(edges, rad, color, width, arrowsize=28):
   if not edges:
       return
   nx.draw_networkx_edges(
       G, pos=POS, edgelist=edges,
       arrows=True, arrowstyle="-|>", arrowsize=arrowsize,
       edge_color=color, width=width,
       connectionstyle=f"arc3,rad={rad}",
       node_size=2000,
       ax=ax,
   )




# Background / secondary edges: thin light grey
draw_edge_batch(bg_edges, rad=0.06, color="#999999", width=1.1)
draw_edge_batch(bg_to_bmi, rad=0.16, color="#777777", width=1.3)
# Within-diet and other lifestyle→diet edges: medium grey
draw_edge_batch(other_edges, rad=0.10, color="#7a7a7a", width=1.4)
# Diet components → Total_Calories (compositional): thicker dark grey
draw_edge_batch(into_calories, rad=0.02, color="#333333", width=2.0)
# Direct causes of BMI: thick black (the identification-critical edges)
draw_edge_batch(edges_into_bmi, rad=0.08, color="black", width=2.6, arrowsize=30)


# ── 5. Annotations, Title, Legend ──
ax.text(0.0, 0.94, "Background", fontsize=8.5, fontweight="semibold", color="#595959", style="italic", ha="center")
ax.text(1.6, 0.88, "Behavior", fontsize=8.5, fontweight="semibold", color="#595959", style="italic", ha="center")
ax.text(3.1, 0.91, "Diet", fontsize=8.5, fontweight="semibold", color="#595959", style="italic", ha="center")
ax.text(4.75, 0.58, "Calories", fontsize=8.5, fontweight="semibold", color="#595959", style="italic", ha="center")
ax.text(6.5, 0.58, "Outcome", fontsize=8.5, fontweight="semibold", color="#595959", style="italic", ha="center")


plt.title("Final Adjudicated Identification DAG for BMI", fontsize=15, fontweight="bold", pad=28, color="#1a1a1a")
fig.text(0.5, 0.915,
        f"Loaded from final_adjudicated_dag_edges.csv ({len(FINAL_EDGES)} directed edges) — "
        "used for adjustment-set identification and ATE estimation",
        fontsize=10.0, style="italic", color="#666666", ha="center")


legend_elements = [
   plt.Line2D([0], [0], marker="o", color="w", label="Background", markerfacecolor="#cfe8ff", markersize=11, markeredgecolor="#4d4d4d"),
   plt.Line2D([0], [0], marker="o", color="w", label="Behavior", markerfacecolor="#d9f2d9", markersize=11, markeredgecolor="#4d4d4d"),
   plt.Line2D([0], [0], marker="o", color="w", label="Diet", markerfacecolor="#ffe6cc", markersize=11, markeredgecolor="#4d4d4d"),
   plt.Line2D([0], [0], marker="o", color="w", label="Calories", markerfacecolor="#ffd27f", markersize=11, markeredgecolor="#4d4d4d"),
   plt.Line2D([0], [0], marker="o", color="w", label="BMI", markerfacecolor="#f4a300", markersize=11, markeredgecolor="#4d4d4d"),
   plt.Line2D([0], [0], color="black", lw=2.6, label="Direct cause of BMI"),
]
ax.legend(handles=legend_elements, loc="lower center", ncol=6, fontsize=8.5,
         bbox_to_anchor=(0.5, -0.06), frameon=True, facecolor="white", edgecolor="lightgrey")


ax.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved refined graph ({len(FINAL_EDGES)} edges from CSV) to: {OUTPUT_PATH}")


