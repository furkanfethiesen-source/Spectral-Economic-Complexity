# Spectral Economic Complexity

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: mypy](https://img.shields.io/badge/type%20checked-mypy-blue.svg)](https://mypy-lang.org/)

An exact, numerically robust, and pure NumPy/SciPy implementation of **Spectral Economic Complexity** (Economic Complexity Index, Product Complexity Index, and Product Space Network Topology) benchmarked longitudinally against the official Harvard Growth Lab Atlas (1995–2024).

---

## Table of Contents
- [Spectral Economic Complexity](#spectral-economic-complexity)
  - [Table of Contents](#table-of-contents)
  - [Overview \& Mathematical Core](#overview--mathematical-core)
    - [Singular Value Duality (Single-SVD Formulation)](#singular-value-duality-single-svd-formulation)
  - [Key Theoretical Innovations \& Rigor](#key-theoretical-innovations--rigor)
  - [Repository Structure](#repository-structure)
  - [Installation \& Environment](#installation--environment)
    - [1. Clone \& Setup](#1-clone--setup)
  - [Quickstart \& CLI Pipeline](#quickstart--cli-pipeline)
  - [Empirical Validation (1995–2024)](#empirical-validation-19952024)
  - [Running Tests](#running-tests)
  - [References](#references)
    - [Data Source \& Attribution](#data-source--attribution)

---

## Overview & Mathematical Core

Economic Complexity measures the amount of productive knowledge and industrial capabilities embodied in an economy's export structure. Traditionally formulated via the Method of Reflections (Hidalgo & Hausmann, 2009), the system converges to a generalized eigenvector problem on an asymmetric random-walk transition matrix:

$$\widetilde{M} = D_c^{-1} M D_p^{-1} M^T$$

where:
- $M \in \{0, 1\}^{C \times P}$ is the binarized country-product adjacency matrix determined by Balassa's Revealed Comparative Advantage ($\text{RCA} \ge 1$).
- $D_c = \text{diag}(k_{c,0})$ and $D_p = \text{diag}(k_{p,0})$ are the diagonal diversity and ubiquity degree matrices.

### Singular Value Duality (Single-SVD Formulation)
Instead of separately solving two distinct, potentially asymmetric eigenvalue problems or non-coincident symmetric projections ($S_c = A A^T$ and $S_p = A^T A$), this repository computes the **Singular Value Decomposition (SVD)** of the normalized bipartite operator:

$$A = D_c^{-1/2} M D_p^{-1/2} = U \Sigma V^T$$

By the singular value duality theorem:
1. $S_c = A A^T$ and $S_p = A^T A$ share identical non-zero eigenvalues $\lambda_i = \sigma_i^2$.
2. $\lambda_2 = \sigma_2^2$ is a unique, algebraically unified spectral gap.
3. The country complexity (ECI) and product complexity (PCI) transition eigenvectors are obtained directly via:
   $$v_2 = D_c^{-1/2} u_2, \quad w_2 = D_p^{-1/2} v_2^\prime$$
4. **Deterministic Orientation:** The sign of $v_2$ is aligned to maintain positive Pearson correlation with diversity $\text{corr}(v_2, k_{c,0}) > 0$, and $w_2$ is aligned with the average ECI of exporting countries. Both are subsequently Z-score standardized to $\mathcal{N}(0, 1)$.

---

## Key Theoretical Innovations & Rigor

1. **Strictly Positive Degree & Non-Singularity:** Iterative pruning (`prune_isolated_nodes`) removes zero-degree countries and products simultaneously, guaranteeing strictly non-singular degree operators $D_c, D_p$ prior to inversion.
2. **Diagonal-Free Product Space Density & Opportunity Gain:**
   - **Proximity ($\Phi$):** Defined via pairwise minimum conditional probability $\phi_{pp'} = \frac{(M^T M)_{pp'}}{\max(k_{p,0}, k_{p',0})}$.
   - **Density ($\omega$):** Correctly excludes the self-loop ($\phi_{pp} = 1$), ensuring that a product is not treated as its own neighbour:
     $$\omega_{cp} = \frac{\sum_{p' \ne p} M_{cp'} \phi_{p'p}}{\sum_{p' \ne p} \phi_{p'p}}$$
   - **Opportunity Gain:** Formulated without product self-contribution to eliminate inflation of unexploited complexity targets.
3. **Information-Theoretic Portfolio Dynamics:**
   - Evaluates specialization divergence $D_{KL}(P_c \parallel Q_{\text{world}}) = \sum_p s_{cp} \log(\text{RCA}_{cp})$ relative to global technological neutrality.
   - Measures temporal structural velocity via the true metric **Jensen-Shannon Distance** $\sqrt{\text{JSD}(P_c^{(t_2)} \parallel P_c^{(t_1)})}$.
   - Computes continuous **Spectral Density Divergence** via Gaussian Kernel Density Estimation (KDE) over a shared grid, enabling direct comparison of networks with differing country counts without spectral truncation.
4. **Spectral Graph Partitioning & Dhillon Co-Clustering:**
   - Bipartite spectral co-clustering follows Dhillon (2001) using $k$-means on $Z = [D_r^{-1/2} U_{1:\ell}; D_c^{-1/2} V_{1:\ell}]$, avoiding artificial coordinate collapse for $K=2$.
   - Fiedler-vector Cheeger sweep-cut minimizing graph conductance $\Phi(S) = \frac{\text{cut}(S, \bar{S})}{\min(\text{vol}(S), \text{vol}(\bar{S}))}$.
   - Optimal cluster selection via the automated eigengap heuristic $k^* = \arg\max_{k} (\lambda_{k+1} - \lambda_k)$ on $L_{\text{sym}}$.

---

## Repository Structure

```text
.
├── src/
│   ├── matrix_builder.py       # Raw trade pivot, Balassa RCA, binarization, iterative pruning
│   ├── spectral_solver.py      # Unified SVD solver for ECI/PCI, connectivity verification
│   ├── network_topology.py     # Product proximity, MST backbone, density, distance, opportunity gain
│   ├── kl_divergence.py        # KL divergence, JSD metric, velocity, KDE spectral density
│   ├── spectral_clustering.py  # Graph Laplacians, Fiedler sweep-cut, NJW & Dhillon co-clustering
│   ├── validation.py           # Benchmark comparison against Harvard Atlas (Pearson, Spearman, MAE)
│   └── pipeline.py             # Reproducible end-to-end CLI entrypoint
├── notebooks/
│   ├── 01_spectral_eci_and_validation.ipynb
│   ├── 02_product_space_and_diversification.ipynb
│   ├── 03_information_theoretic_dynamics.ipynb
│   └── 04_spectral_graph_partitioning.ipynb
├── tests/                      # Full pytest test suite (76 tests, 100% pass)
├── data/
│   ├── raw/                    # Raw bilateral trade flows and Harvard benchmark rankings
│   └── processed/              # Generated panel datasets and validation summaries
├── reports/
│   ├── figures/                # Publication-ready vector graphics (PDF)
│   └── sample_filter_experiment.csv
└── pyproject.toml              # Unified package and dependency specifications
```

---

## Installation & Environment

The project is managed using [`uv`](https://github.com/astral-sh/uv).

### 1. Clone & Setup
```bash
git clone https://github.com/furkanfethiesen/spectral-economic-complexity.git
cd spectral-economic-complexity

# Create virtual environment and install core + dev dependencies
uv sync --all-extras
```

---

## Quickstart & CLI Pipeline

Run the end-to-end spectral economic complexity pipeline on 4-digit HS92 data:

```bash
# Analyze year 2020 (HS 4-digit by default)
uv run python -m src.pipeline --year 2020

# Run multi-year batch with custom output path
uv run python -m src.pipeline --years 1995 2005 2015 2024 --output-dir data/processed

# Process 1-digit aggregated macro-sectors
uv run python -m src.pipeline --year 2020 --digits 1
```

The pipeline outputs:
- `eci_<year>_<digits>digit.csv`: Ranked country ECI scores.
- `pci_<year>_<digits>digit.csv`: Ranked product PCI scores.
- `pipeline_summary_<year>_<digits>digit.json`: Network metadata, $\lambda_2$, and Harvard Atlas validation metrics.

---

## Empirical Validation (1995–2024)

Computed ECI scores have been validated against the official Harvard Growth Lab Atlas benchmark across the full 30-year panel (`1995–2024`):

| Resolution | Pearson $r$ | Spearman $\rho$ | Rank MAE ($\Delta$ rank) | Score MAE |
|---|---|---|---|---|
| **HS 4-digit (~1,240 products)** | **0.967** | **0.981** | **5.62** | **0.198** |
| **HS 1-digit (10 sectors)** | 0.465 | 0.438 | 33.72 | 0.852 |

> **Key Finding:** Collapsing the product resolution from 4-digit HS categories to 1-digit broad macro-sectors results in massive structural information loss ($\Delta \rho \approx 0.54$, rank error jumps six-fold), demonstrating the critical importance of fine-grained capability networks.

---

## Running Tests

Execute the complete test suite:

```bash
uv run pytest -v
```

All 76 tests cover matrix construction, singularity guards, SVD eigenvalue duality, Markov equivalence, sweep-cut conductance, Newman modularity, and ground-truth validation.

---

## References

1. **Hidalgo, C. A., & Hausmann, R.** (2009). *The building blocks of economic complexity.* Proceedings of the National Academy of Sciences, 106(26), 10570-10575.
2. **Hidalgo, C. A., Klinger, B., Barabási, A. L., & Hausmann, R.** (2007). *The product space conditions the development of nations.* Science, 317(5837), 482-487.
3. **Dhillon, I. S.** (2001). *Co-clustering documents and words using bipartite spectral graph partitioning.* Proceedings of the seventh ACM SIGKDD international conference on Knowledge discovery and data mining, 269-274.
4. **Ng, A. Y., Jordan, M. I., & Weiss, Y.** (2001). *On spectral clustering: Analysis and an algorithm.* Advances in Neural Information Processing Systems (NeurIPS), 14.
5. **Balassa, B.** (1965). *Trade liberalisation and "revealed" comparative advantage.* The Manchester School, 33(2), 99-123.

---

### Data Source & Attribution

* **Trade & Benchmark Data:** Bilateral international trade flows (HS92 classification, 1995–2024) and official Economic Complexity Index (ECI) benchmarks are sourced from **The Growth Lab at Harvard University**, *The Atlas of Economic Complexity* (Harvard Dataverse), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

