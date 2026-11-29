# Phase 2 Roadmap: Modular Notebook Architecture & Visualization Suite

This document outlines the implementation plan for the exploratory analysis, empirical visualization notebooks, and remaining engineering refinements for the `spectral-economic-complexity` pipeline.

---

## 1. Repository & Documentation Structure

To prevent monolithic notebooks, high memory overhead, and visual clutter, analysis is separated into **four modular Jupyter notebooks** under `notebooks/`. All core numerical computations remain strictly encapsulated inside `src/`.

```text
notebooks/
├── 01_spectral_eci_and_validation.ipynb
├── 02_product_space_and_diversification.ipynb
├── 03_information_theoretic_dynamics.ipynb
└── 04_spectral_graph_partitioning.ipynb
```

### Reference Documentation Alignment
Maintain the two theoretical documents as separate, cross-referenced files under `docs/`:
- `docs/01_pipeline_mathematical_foundations.pdf`: Code-mapped pipeline reference covering `matrix_builder`, `spectral_solver`, `network_topology`, and `validation`.
- `docs/02_spectral_graph_partitioning_theory.pdf`: Theoretical monograph covering Graph Laplacians, Rayleigh quotient relaxations, two-step bipartite spectral positivity, Davis-Kahan perturbation bounds, and automated $k^*$ selection criteria.

---

## 2. Notebook Specifications & Visualization Blueprints

### Notebook 1: `01_spectral_eci_and_validation.ipynb`
* **Target Modules:** `src.matrix_builder`, `src.spectral_solver`, `src.validation`
* **Data Inputs:** `data/processed/aggregation_comparison_report.csv`, `data/processed/country_validation_panel.csv`
* **Core Research Question:** *How faithfully does symmetric spectral decomposition replicate the official Harvard Growth Lab rankings across 1995–2024, and where does 1-digit sector aggregation introduce structural distortion?*
* **Required Visualizations:**
  1. **Longitudinal Accuracy & Aggregation Loss Time-Series (1995–2024):** Dual-panel line plot comparing 1-digit vs. 4-digit Spearman rank correlation ($\rho$) and Rank MAE ($\text{MAE}_{\text{rank}}$) across 30 years.
  2. **45-Degree Parity & Asymmetric Distortion Scatter:** `eci_official` (x-axis) vs. `eci_4digit` (y-axis) with `eci_1digit` overlaid in low-opacity background. Annotate commodity-exporter downward penalties (`NOR`, `RUS`, `SAU`) and apparel-exporter upward inflation (`BGD`, `HTI`).
  3. **30-Year Country Trajectory Bump Chart:** Multi-line rank evolution (`1995–2024`) for selected economies (`TUR`, `CHN`, `KOR`, `DEU`, `USA`, `BRA`, `NOR`).

---

### Notebook 2: `02_product_space_and_diversification.ipynb`
* **Target Modules:** `src.matrix_builder`, `src.spectral_solver`, `src.network_topology`
* **Core Research Question:** *What is the topological structure of the global Product Space, and what are the Pareto-optimal industrial diversification targets for specific economies?*
* **Required Visualizations:**
  1. **Product Space Backbone Graph (`compute_product_space_backbone`):** Force-directed (`Kamada-Kawai` / `Spring`) network layout combining the Maximum Spanning Tree (MST) and high-proximity edges ($\phi_{pp'} \ge 0.55$). Scale node size by product ubiquity ($k_{p,0}$) and color by Product Complexity Index ($\text{PCI}$). Highlight active competitive exports ($M_{cp} = 1$) for a target country (e.g., `TUR`).
  2. **Pareto-Optimal Diversification Frontier:** Scatter plot of unexploited products ($M_{cp} = 0$) for a target country plotting Capability Distance ($d_{cp}$, x-axis) against Opportunity Gain (y-axis), highlighting and labeling the non-dominated Pareto frontier.

---

### Notebook 3: `03_information_theoretic_dynamics.ipynb`
* **Target Modules:** `src.matrix_builder`, `src.spectral_solver`, `src.kl_divergence`
* **Core Research Question:** *How far do national export portfolios diverge from global market neutrality ($D_{KL}$), and which economies experienced the fastest structural transformation ($\sqrt{JSD}$ velocity) between 1995 and 2024?*
* **Required Visualizations:**
  1. **Specialization Divergence vs. ECI Phase-Space:** Quadrant scatter plot of $D_{KL}(P_c \parallel Q_{\text{world}})$ (x-axis) against $\text{ECI}$ (y-axis) separating specialized high-complexity hubs (`CHE`), diversified industrial hubs (`DEU`, `JPN`), and resource-concentrated exporters.
  2. **Temporal Structural Transformation Velocity Lollipop Chart:** Horizontal ranked comparison of Jensen-Shannon Distance ($\sqrt{JSD(P_c^{(t_2)} \parallel P_c^{(t_1)})}$) across decade intervals (`1995–2005`, `2005–2015`, `2015–2024`) identifying fastest-transforming vs. structurally stagnant economies.

---

### Notebook 4: `04_spectral_graph_partitioning.ipynb`
* **Target Modules:** `src.network_topology`, `src.spectral_clustering`
* **Core Research Question:** *What natural economic blocks and country-product co-clusters emerge from spectral partitioning of the trade network, and how does eigenspace stability behave at higher $k$?*
* **Required Visualizations:**
  1. **Normalized Laplacian Spectrum & Eigengap Plot:** Eigenvalue curve ($\lambda_1, \dots, \lambda_{20}$ of $L_{\text{sym}}$) paired with a bar chart of consecutive eigengaps ($\lambda_{k+1} - \lambda_k$) to justify optimal cluster count $k^*$.
  2. **Fiedler-Seriated Adjacency Heatmap:** Country similarity matrix $S$ (and product proximity matrix $\Phi$) reordered by the Fiedler vector ($v_2$) to reveal block-diagonal community structure.
  3. **Ng-Jordan-Weiss Unit Hypersphere Spectral Embedding:** 2D/3D scatter plot of row-normalized eigenvector coordinates ($T_{i,2}, T_{i,3}$) colored by assigned cluster ID.
  4. **Dhillon Bipartite Co-Clustering Block Matrix:** Binary heatmap of adjacency matrix $M$ with rows sorted by `row_labels` and columns sorted by `col_labels`, visually demonstrating simultaneous country-product block matching.

---

## 3. Core Codebase & Engineering Refinements (Checklist)

Before or alongside notebook execution, complete the following high-priority improvements in `src/` and `tests/`:

- [x] **Automated $k^*$ Selection in `spectral_clustering.py`:** Implement `compute_eigengap_k` and `recursive_fiedler_bipartitioning` (conductance-gated) to align the codebase 100% with Section 7.2 of theoretical monograph.
- [x] **Vectorize `sweep_cut` in `spectral_clustering.py`:** Replace the inner $O(N^2)$ Python loop with vectorized boolean mask slicing (`W[u, in_set].sum()`) for faster execution on 4-digit product graphs ($P \approx 1240$).
- [x] **Isolate RNG State in `spectral_clustering.py`:** Replace global `np.random.seed(seed)` calls with `np.random.default_rng(seed)` passed directly into `scipy.cluster.vq.kmeans2`.
- [x] **Align Row-Normalization Order in `bipartite_spectral_coclustering`:** Verify row L2-normalization precedes degree inverse-square-root scaling ($D_r^{-1/2}, D_c^{-1/2}$) or follows Dhillon's exact spectral embedding projection (`normalize_embedding=False` by default).
- [x] **Optimize Pairwise Divergence Memory in `kl_divergence.py`:** Compute only upper-triangular pairs (`np.triu_indices`) in `compute_pairwise_portfolio_divergence` to halve runtime and avoid repeated $(C, P)$ tensor allocations.
- [x] **End-to-End CLI Pipeline (`pipeline.py`):** Create a reproducible command-line entry point to execute data loading, spectral solving, topology analysis, validation reports, and figure exports in a single run.
- [x] **Tempfile Isolation in `tests/test_validation.py`:** Migrate manual `try/finally` CSV file cleanup to `tempfile.TemporaryDirectory` for parallel-safe test runs.