# Project Implementation Roadmap: `spectral-economic-complexity`

This document outlines the end-to-end engineering and mathematical roadmap for building a zero-dependency (pure NumPy/SciPy) spectral graph analysis pipeline on the **Harvard Atlas of Economic Complexity** dataset.

---

## Architecture Overview: Hybrid Design

* **Core Mathematical Engine (`src/*.py`):** Modular, type-safe, and unit-tested Python scripts handling matrix construction, eigendecomposition, graph topology, and ground-truth validation.
* **Exploratory Analysis & Reporting (`notebooks/*.ipynb`):** Narrative Jupyter notebooks importing the core modules from `src/` to generate phase-space trajectories, network visualizations, and policy insights.
* **Configuration Strategy:** No external YAML/JSON config files. Fixed parameters (`rca_threshold=1.0`, year bounds, data paths) are managed via a frozen `@dataclass` (`AnalysisParams`).

---

## Step-by-Step Implementation Plan

### Phase 1: Data Acquisition & Granularity Scaling
* **Tasks:**
  - [X] Initialize the repository structure (`src/`, `notebooks/`, `tests/`, `data/raw/`).
  - [X] Add `data/raw/` to `.gitignore` to keep large datasets out of version control while including proper CC BY 4.0 attribution in `README.md`.
  - [X] Prototype the ingestion pipeline using the 1-digit macro dataset (`hs92_country_product_year_1.csv`).
  - [X] Download and integrate the 4-digit product-level dataset (`hs92_country_product_year_4.csv`, ~1,240+ products) alongside the official benchmark file (`growth_proj_eci_rankings.csv`).
* **Rationale:** The 1-digit aggregation collapses the global economy into 10 broad sectors, smoothing out critical structural differences. High-resolution spectral separation ($r > 0.99$ correlation with official rankings) only emerges at the 4-digit product granularity.

---

### Phase 2: Bipartite Matrix Construction & $RCA$ Filtering (`src/matrix_builder.py`)
* **Tasks:**
  - [X] Construct the country-product export matrix $X^{(t)} \in \mathbb{R}^{C \times P}$ for a given year $t$.
  - [X] Compute the Balassa Revealed Comparative Advantage ($RCA$) matrix in vectorized form:
    $$RCA_{cp} = \frac{X_{cp} / \sum_{p'} X_{cp'}}{\sum_{c'} X_{c'p} / \sum_{c', p'} X_{c'p'}}$$
  - [X] Binarize the network into an adjacency matrix $M_{cp} = \mathbb{I}(RCA_{cp} \ge 1)$.
  - [X] Compute diversity ($k_{c,0} = \sum_p M_{cp}$) and ubiquity ($k_{p,0} = \sum_c M_{cp}$) vectors, and filter out isolated nodes ($k_{c,0} = 0$ or $k_{p,0} = 0$).
* **Rationale:** Raw trade volumes allow large economies (e.g., China, USA, Germany) to dominate the spectrum. $RCA$ normalization removes scale bias, while pruning zero-degree nodes prevents division-by-zero (`NaN`/`Inf`) singularities when inverting degree matrices.

---

### Phase 3: Spectral Decomposition via Similarity Transformation (`src/spectral_solver.py`)
* **Tasks:**
  - [X] Form the degree matrices $D_c = \text{diag}(k_{c,0})$ and $D_p = \text{diag}(k_{p,0})$.
  - [X] Instead of solving the asymmetric row-stochastic Markov transition matrix $\tilde{M} = D_c^{-1} M D_p^{-1} M^T$ directly, construct the similar symmetric positive semi-definite matrix:
    $$S = D_c^{-1/2} M D_p^{-1} M^T D_c^{-1/2}$$
  - [X] Solve the symmetric eigenproblem via `np.linalg.eigh(S)`, extract the eigenvector $\vec{u}_2$ corresponding to the second-largest eigenvalue $\lambda_2$, and map back via $\vec{v}_2 = D_c^{-1/2} \vec{u}_2$.
  - [X] Resolve sign ambiguity (enforce positive correlation with diversity $k_{c,0}$) and apply Z-score normalization to obtain $\text{ECI}$.
  - [X] Repeat the symmetric procedure on the product projection $S_p = D_p^{-1/2} M^T D_c^{-1} M D_p^{-1/2}$ to compute the Product Complexity Index ($\text{PCI}$).
* **Rationale:** Solving an asymmetric matrix with `np.linalg.eig` can introduce spurious complex components ($+0.0j$) due to floating-point precision limits. Exploiting the similarity transform $S = D_c^{1/2} \tilde{M} D_c^{-1/2}$ guarantees strictly real eigenvalues, orthogonal eigenvectors, and faster numerical convergence.

---

### Phase 4: Ground-Truth Validation (`src/validation.py`)
* **Tasks:**
  - [X] Merge computed $\text{ECI}_{\text{numpy}}$ scores with official `eci_hs92` rankings from `growth_proj_eci_rankings.csv` across overlapping country ISO codes and years.
  - [X] Compute Pearson ($r$) and Spearman ($\rho$) rank correlations, plus Mean Absolute Error (MAE).
  - [X] Quantify information loss caused by sector aggregation by comparing 1-digit (`_1.csv`) vs. 4-digit (`_4.csv`) correlation scores against ground truth.
* **Rationale:** Eigenvectors are invariant up to sign and scalar multiplication. Benchmarking against Harvard's published outputs verifies both sign alignment and numerical accuracy before downstream topological modeling.

---

### Phase 5: Product Space Topology & Proximity Network (`src/network_topology.py`)
* **Tasks:**
  - [X] Compute the symmetric product proximity matrix $\phi_{pp'}$ using minimum pairwise conditional probabilities:
    $$\phi_{pp'} = \min\left(P(RCA_p \ge 1 \mid RCA_{p'} \ge 1),\; P(RCA_{p'} \ge 1 \mid RCA_p \ge 1)\right)$$
  - [X] Extract the Maximum Spanning Tree (MST) to reveal the core backbone of industrial capabilities.
  - [X] Implement density/distance metrics ($d_{cp}$) measuring how close a country's current export basket is to unexploited products ($RCA_{cp} < 1$).
* **Rationale:** $\text{ECI}$ collapses structural capability into a single scalar. The proximity graph exposes the underlying manifold of industrial relatedness, enabling path-dependent diversification modeling.

---

## Final Synthesis & Advanced Analysis (`notebooks/`)

Once the core engine is validated, execute the final analytical synthesis across three lenses:

1. **Temporal Phase-Space & Attractor Dynamics (1995–2024):**
   - Solve the spectrum across all 30 years and plot vector fields in the $(\text{ECI}_t, \text{ECI}_{t+5} - \text{ECI}_t)$ phase plane.
   - Identify structural traps (low-complexity attractors) versus breakout trajectories (e.g., South Korea, China, Poland, Turkey).
2. **Pareto-Optimal Diversification Paths:**
   - For a target economy (e.g., Turkey), filter non-competitive products ($RCA < 1$) and identify the Pareto frontier minimizing capability distance ($d_{cp}$) while maximizing complexity gain ($\text{PCI}_p$ and Complexity Outlook Gain).
3. **Information-Theoretic Fragility Analysis:**
   - Compute each country's export portfolio Shannon entropy $H(c) = -\sum_p s_{cp} \log_2 s_{cp}$ and analyze the joint $(H(c), \text{ECI}_c)$ distribution to separate high-income, low-diversity resource economies from diversified industrial hubs.