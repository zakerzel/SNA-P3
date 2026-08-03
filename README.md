# SNA Project 3 — GitHub Collaboration Network

Team: Gael, Joel and Josué  
Course: Social Network Analysis

## Project overview

This project builds a collaboration network from public GitHub repositories related to data engineering, ETL and Apache Airflow.

- **Nodes:** GitHub developers.
- **Edges:** two developers are connected when they contributed to the same sampled repository.
- **Edge weight:** number of sampled repositories shared by the pair.

The analysis includes global network measures, centrality, Louvain community detection and link prediction.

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

## Repository structure

```text
├── Project3_GitHub_Collaboration.ipynb
├── project3.py
├── run_project.py
├── requirements.txt
├── data/
│   ├── repositories.csv
│   ├── contributors.csv
│   ├── nodes.csv
│   ├── edges.csv
│   └── github_collaboration_network.gexf
└── outputs/
    ├── figures/
    └── tables/
```

## Run the project

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Run the notebook or execute:

```bash
python run_project.py
```

A GitHub token is requested at runtime and is not stored in the repository.

## Notes

The network is a one-mode projection of developers and repositories. Contributors from the same repository form dense groups, so the high clustering coefficient partly reflects the network construction method. Link-prediction scores indicate structural proximity, not guaranteed future collaboration.
