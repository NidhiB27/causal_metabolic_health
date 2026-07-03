# Causal AI on NHANES — BMI Treatment Effects


A causal pipeline on cross-sectional NHANES observational data. The
project has two parts:


1. **Comparative Causal Discovery** — applies three causal discovery
  methods (PC, GES, DirectLiNGAM), compares the resulting graphs, and selects the
  most plausible DAG using domain background knowledge (tiered constraints).
2. **Causal Inference** — using the selected DAG, identifies valid adjustment sets
  and estimates the Average Treatment Effect (ATE) on **BMI** for four treatments:
  - Treatment A: Vigorous Physical Activity (binary)
  - Treatment B: Total Calorie Intake (continuous)
  - Treatment C: Protein Intake (continuous)
  - Treatment D: Carbohydrate Intake (continuous)


## Repository layout


Following is the data, code, and output organization:


```text
causal_ai/
├── data/
│   ├── nhanes.csv              # raw dataset (read-only, never modified)
│   ├── cleaned/                # primary + sensitivity cleaned datasets
│   ├── analysis_ready/         # complete-case discovery/inference subsets
├── src/
│   ├── 1_audit_data.py        # audit raw data: distributions, suspicious values, correlations
│   ├── 2_clean_data.py         # produce primary and sensitivity cleaned datasets
│   ├── 3_prepare_causal_discovery.py # build analysis-ready subsets, tier specification
│   ├── 4_run_causal_discovery.py # run PC, GES, DirectLiNGAM across datasets
│   ├── 5_compare_causal_discovery.py # compare methods, select base graph
│   ├── 6_prepare_adjudication.py # build edge-by-edge adjudication worksheet
│   ├── 7_visualize_dag.py     # plot final adjudicated DAG
│   └── 8_causal_inference.py  # validate adjustment sets, estimate ATEs
├── outputs/
│   ├── discovery/              # edge lists, comparison metrics, final DAG
│   └── inference/              # ATE results, refutations, sensitivity, report
├── figures/                    # discovery + inference plots
├── reports/                    # audit and cleaning summaries
└── requirements.txt


Requires **Python 3.13** (tested with 3.13.13).


```bash
cd /path/to/causal_ai
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


> **Note on paths:** all scripts resolve the project root relative to their own
> location (`BASE = parent of src/`), so the project runs from any directory
> with no configuration needed.


## Running the pipeline


Run the scripts in order from the project root:


| Step | Script | Purpose | Key outputs |
|------|--------|---------|-------------|
| 1 | `python src/1_audit_data.py` | Audit raw data: distributions, suspicious values, correlations | `reports/audit_*.csv`, `reports/audit_summary.md`, `figures/` |
| 2 | `python src/2_clean_data.py` | Produce primary and sensitivity (winsorized) cleaned datasets; raw data untouched | `data/cleaned/*.csv`, `reports/cleaning_*.csv` |
| 3 | `python src/3_prepare_causal_discovery.py` | Build analysis-ready subsets (core 11-var / extended 14-var), tier specification, forbidden edges | `data/analysis_ready/*.csv`, `outputs/discovery/discovery_tier_specification.csv`, `discovery_forbidden_edges.csv` |
| 4 | `python src/4_run_causal_discovery.py` | Run PC (Fisher-z + KCI), GES, and DirectLiNGAM across datasets, plus alpha-stability and bootstrap robustness | `outputs/discovery/*_edges.csv`, `discovery_run_log.csv` |
| 5 | `python src/5_compare_causal_discovery.py` | Compare methods (SHD, adjacency/direction agreement), robustness metrics, select base graph | `discovery_method_comparison_metrics.csv`, `selected_graph_edges.csv`, `selected_method.json` |
| 6 | `python src/6_prepare_adjudication.py` | Build edge-by-edge adjudication worksheet for human DAG review (no final DAG created here) | `discovery_adjudication_worksheet.csv` |
| 7 | `python src/7_visualize_dag.py` | Plot the final adjudicated DAG | `figures/` DAG plot |
| 8 | `python src/8_causal_inference.py` | Validate adjustment sets (d-separation), estimate ATEs for the four treatments with DoWhy, run refutation and sensitivity checks | `outputs/inference/ate_results.csv`, `refutation_results.csv`, `sensitivity_results.csv`, `summary_report.md` |


Each script fails if a required input from an earlier step is missing.
The final adjudicated DAG (`outputs/discovery/final_adjudicated_dag_edges.csv`)
is produced by manual review of the adjudication worksheet between steps 6 and 7.


## Results


- Discovery comparison: `outputs/discovery/discovery_phase4b_comparison_summary.md`
- Final ATE estimates and interpretation: `outputs/inference/summary_report.md`
 and `outputs/inference/ate_results.csv`


## Caveats


- Data are cross-sectional and observational: estimates are associational-causal
 under strong assumptions (no unmeasured confounding, correct DAG); reverse
 causality and measurement error cannot be ruled out.
- No survey weights are available in the provided CSV, so estimates are not
 nationally representative.
- Diet variables are compositionally dependent (calories ≈ sum of macros), so
 discovered edge directions within the diet subgraph should be treated with
 caution.