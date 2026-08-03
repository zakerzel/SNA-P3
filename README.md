# SNA Project 3 — GitHub Collaboration Network

Team: Gael, Joel and Josué  
Course: Social Network Analysis

## Overview

This project maps a collaboration network from public GitHub repositories related to data engineering, ETL and Apache Airflow.

- **Nodes:** GitHub developers
- **Edges:** developers who contributed to the same sampled repository
- **Edge weight:** number of sampled repositories shared by a pair

The analysis covers network characteristics, centrality, Louvain communities and link prediction.

## Main results

| Metric | Value |
|---|---:|
| Developers | 191 |
| Collaboration links | 1,691 |
| Connected components | 10 |
| Average clustering | 0.9770 |
| Communities | 12 |
| Modularity | 0.8572 |

The highest-ranked missing link was `marcosmarxm — mistercrunch`, with a combined score of `0.8746`.

## Files

```text
├── Project3_GitHub_Collaboration.ipynb
├── project3.py
├── run_project.py
├── requirements.txt
└── outputs/
    └── tables/
        ├── network_summary.csv
        └── link_predictions.csv
```

The `data/` folder, complete result tables and figures are generated automatically when the project is executed.

## Run locally

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python run_project.py
```

A GitHub token is requested at runtime and is not stored in the repository.

OR

Run the notebook
## Note

The graph is a one-mode projection of developers and repositories. Contributors from the same repository form dense groups, so the high clustering coefficient partly reflects the construction method. Link-prediction scores indicate structural proximity, not guaranteed future collaboration.
