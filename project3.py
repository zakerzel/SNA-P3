from __future__ import annotations

import getpass
import os
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import community as community_louvain
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
FIGURES = BASE / "outputs" / "figures"
TABLES = BASE / "outputs" / "tables"
for folder in (DATA, FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

QUERIES = [
    "topic:data-engineering stars:>20",
    "topic:etl stars:>20",
    "topic:apache-airflow stars:>50",
]
REPOS_PER_QUERY = 5
CONTRIBUTORS_PER_REPO = 20
MIN_CONTRIBUTIONS = 2
TOP_PREDICTIONS = 25
SEED = 42


def request_token() -> str:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        return token
    print("The token is used only during this execution and is not saved.")
    return getpass.getpass("GitHub token: ").strip()


def api_get(url: str, token: str, params: dict | None = None):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "UPY-SNA-Project3",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(4):
        response = requests.get(url, headers=headers, params=params, timeout=40)
        if response.status_code == 200:
            return response.json()
        if response.status_code == 401:
            raise RuntimeError("GitHub rejected the token.")
        if response.status_code in (403, 429):
            wait = min(10 * (attempt + 1), 40)
            print(f"Rate limit reached. Waiting {wait}s...")
            time.sleep(wait)
            continue
        if response.status_code == 404:
            return []
        try:
            message = response.json().get("message", response.text)
        except ValueError:
            message = response.text
        raise RuntimeError(f"GitHub API error {response.status_code}: {message}")
    raise RuntimeError(f"GitHub request failed: {url}")


def is_bot(login: str) -> bool:
    value = login.lower()
    return (
        value.endswith("[bot]")
        or value.endswith("-bot")
        or value.startswith("bot-")
        or "dependabot" in value
        or "renovate" in value
    )


def collect_data(token: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\nSTEP 1/5 - Searching repositories")
    repositories: dict[str, dict] = {}

    for query in QUERIES:
        result = api_get(
            "https://api.github.com/search/repositories",
            token,
            {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": REPOS_PER_QUERY,
            },
        )
        for repo in result.get("items", []):
            repositories[repo["full_name"]] = {
                "repository": repo["full_name"],
                "url": repo["html_url"],
                "description": repo.get("description") or "",
                "stars": int(repo.get("stargazers_count", 0)),
                "forks": int(repo.get("forks_count", 0)),
                "language": repo.get("language") or "Unknown",
            }

    repos = pd.DataFrame(repositories.values())
    if repos.empty:
        raise RuntimeError("No repositories were found.")
    repos = repos.sort_values("stars", ascending=False).reset_index(drop=True)

    print("\nSTEP 2/5 - Downloading contributors")
    rows: list[dict] = []
    for index, repository in enumerate(repos["repository"], start=1):
        print(f"[{index}/{len(repos)}] {repository}")
        contributors = api_get(
            f"https://api.github.com/repos/{repository}/contributors",
            token,
            {"per_page": CONTRIBUTORS_PER_REPO, "anon": "false"},
        )
        for contributor in contributors:
            login = contributor.get("login")
            count = int(contributor.get("contributions", 0))
            if not login or is_bot(login) or count < MIN_CONTRIBUTIONS:
                continue
            rows.append(
                {
                    "repository": repository,
                    "developer": login,
                    "contributions": count,
                    "profile_url": contributor.get("html_url", ""),
                }
            )

    contributors = pd.DataFrame(rows)
    if contributors.empty:
        raise RuntimeError("No contributors passed the filters.")

    repos.to_csv(DATA / "repositories.csv", index=False)
    contributors.to_csv(DATA / "contributors.csv", index=False)
    return repos, contributors


def build_graph(contributors: pd.DataFrame) -> nx.Graph:
    print("\nSTEP 3/5 - Building collaboration network")
    graph = nx.Graph()

    totals = contributors.groupby("developer")["contributions"].sum()
    repo_counts = contributors.groupby("developer")["repository"].nunique()
    for developer in totals.index:
        graph.add_node(
            developer,
            total_contributions=int(totals.loc[developer]),
            repositories=int(repo_counts.loc[developer]),
        )

    for repository, group in contributors.groupby("repository"):
        developers = sorted(group["developer"].unique())
        for source, target in combinations(developers, 2):
            if graph.has_edge(source, target):
                graph[source][target]["weight"] += 1
                graph[source][target]["repositories"].append(repository)
            else:
                graph.add_edge(source, target, weight=1, repositories=[repository])

    nodes = pd.DataFrame(
        {
            "developer": list(graph.nodes()),
            "degree": [graph.degree(n) for n in graph.nodes()],
            "weighted_degree": [graph.degree(n, weight="weight") for n in graph.nodes()],
            "total_contributions": [graph.nodes[n]["total_contributions"] for n in graph.nodes()],
            "repositories": [graph.nodes[n]["repositories"] for n in graph.nodes()],
        }
    )
    edges = pd.DataFrame(
        [
            {
                "source": u,
                "target": v,
                "weight": data["weight"],
                "repositories": " | ".join(data["repositories"]),
            }
            for u, v, data in graph.edges(data=True)
        ]
    )
    nodes.to_csv(DATA / "nodes.csv", index=False)
    edges.to_csv(DATA / "edges.csv", index=False)

    gexf_graph = graph.copy()
    for _, _, data in gexf_graph.edges(data=True):
        data["repositories"] = " | ".join(data.get("repositories", []))
    nx.write_gexf(gexf_graph, DATA / "github_collaboration_network.gexf")
    return graph


def analyze(graph: nx.Graph):
    print("\nSTEP 4/5 - Calculating measures")
    components = list(nx.connected_components(graph))
    largest = graph.subgraph(max(components, key=len)).copy()

    degree = nx.degree_centrality(graph)
    closeness = nx.closeness_centrality(graph)
    betweenness = nx.betweenness_centrality(
        graph, k=min(200, graph.number_of_nodes()), seed=SEED
    )
    pagerank = nx.pagerank(graph, weight="weight")
    partition = community_louvain.best_partition(graph, weight="weight", random_state=SEED)
    modularity = community_louvain.modularity(partition, graph, weight="weight")

    summary = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "average_degree": 2 * graph.number_of_edges() / graph.number_of_nodes(),
        "connected_components": len(components),
        "largest_component_nodes": largest.number_of_nodes(),
        "largest_component_fraction": largest.number_of_nodes() / graph.number_of_nodes(),
        "average_clustering": nx.average_clustering(graph),
        "transitivity": nx.transitivity(graph),
        "average_shortest_path_lcc": nx.average_shortest_path_length(largest),
        "diameter_lcc": nx.diameter(largest),
        "communities": len(set(partition.values())),
        "modularity": modularity,
    }
    summary_df = pd.DataFrame({"metric": summary.keys(), "value": summary.values()})
    centrality = pd.DataFrame(
        {
            "developer": list(graph.nodes()),
            "degree": [graph.degree(n) for n in graph.nodes()],
            "weighted_degree": [graph.degree(n, weight="weight") for n in graph.nodes()],
            "degree_centrality": [degree[n] for n in graph.nodes()],
            "betweenness_centrality": [betweenness[n] for n in graph.nodes()],
            "closeness_centrality": [closeness[n] for n in graph.nodes()],
            "pagerank": [pagerank[n] for n in graph.nodes()],
            "community": [partition[n] for n in graph.nodes()],
        }
    ).sort_values("pagerank", ascending=False)

    summary_df.to_csv(TABLES / "network_summary.csv", index=False)
    centrality.to_csv(TABLES / "centrality_results.csv", index=False)
    centrality[["developer", "community", "degree", "pagerank"]].to_csv(
        TABLES / "communities.csv", index=False
    )
    return summary_df, centrality, partition


def predict_links(graph: nx.Graph) -> pd.DataFrame:
    candidates: set[tuple[str, str]] = set()
    for source in graph.nodes():
        neighbors = set(graph.neighbors(source))
        distance_two: set[str] = set()
        for neighbor in neighbors:
            distance_two.update(graph.neighbors(neighbor))
        for target in distance_two - neighbors - {source}:
            candidates.add(tuple(sorted((source, target))))

    cn = {pair: len(list(nx.common_neighbors(graph, *pair))) for pair in candidates}
    jaccard = {(u, v): score for u, v, score in nx.jaccard_coefficient(graph, candidates)}
    adamic = {(u, v): score for u, v, score in nx.adamic_adar_index(graph, candidates)}
    resource = {
        (u, v): score for u, v, score in nx.resource_allocation_index(graph, candidates)
    }
    pref = {(u, v): score for u, v, score in nx.preferential_attachment(graph, candidates)}

    rows = [
        {
            "developer_1": u,
            "developer_2": v,
            "common_neighbors": cn[(u, v)],
            "jaccard": jaccard[(u, v)],
            "adamic_adar": adamic[(u, v)],
            "resource_allocation": resource[(u, v)],
            "preferential_attachment": pref[(u, v)],
        }
        for u, v in candidates
    ]
    result = pd.DataFrame(rows)
    metrics = [
        "common_neighbors",
        "jaccard",
        "adamic_adar",
        "resource_allocation",
        "preferential_attachment",
    ]
    normalized: list[str] = []
    for metric in metrics:
        name = f"{metric}_normalized"
        normalized.append(name)
        low, high = result[metric].min(), result[metric].max()
        result[name] = (result[metric] - low) / (high - low) if high > low else 0.0
    result["combined_score"] = result[normalized].mean(axis=1)
    result = result.sort_values(
        ["combined_score", "common_neighbors", "adamic_adar"], ascending=False
    ).head(TOP_PREDICTIONS)
    result.to_csv(TABLES / "link_predictions.csv", index=False)
    return result


def create_figures(graph, centrality, partition, predictions) -> None:
    print("\nSTEP 5/5 - Generating figures")
    counts = Counter(dict(graph.degree()).values())
    x = np.array(sorted(counts))
    y = np.array([counts[value] for value in x])

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, s=24)
    plt.xlabel("Degree")
    plt.ylabel("Number of developers")
    plt.title("Degree Distribution")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "degree_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(x[x > 0], y[x > 0], s=24)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Degree (log scale)")
    plt.ylabel("Frequency (log scale)")
    plt.title("Degree Distribution - Log-Log")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "degree_distribution_loglog.png", dpi=300)
    plt.close()

    selected = centrality.head(min(300, len(centrality)))["developer"].tolist()
    subgraph = graph.subgraph(selected).copy()
    if subgraph.number_of_nodes() and not nx.is_connected(subgraph):
        subgraph = subgraph.subgraph(max(nx.connected_components(subgraph), key=len)).copy()
    position = nx.spring_layout(subgraph, seed=SEED, weight="weight", k=0.25)
    lookup = centrality.set_index("developer")
    sizes = [45 + 2500 * lookup.loc[n, "pagerank"] for n in subgraph.nodes()]
    colors = [partition[n] for n in subgraph.nodes()]
    widths = [0.25 + 0.35 * subgraph[u][v].get("weight", 1) for u, v in subgraph.edges()]

    plt.figure(figsize=(11, 8))
    nx.draw_networkx_edges(subgraph, position, alpha=0.18, width=widths)
    nx.draw_networkx_nodes(
        subgraph, position, node_size=sizes, node_color=colors, cmap="tab20", alpha=0.9
    )
    labels = centrality.head(12)["developer"].tolist()
    nx.draw_networkx_labels(
        subgraph, position, labels={n: n for n in labels if n in subgraph}, font_size=7
    )
    plt.title("GitHub Data Engineering Collaboration Network")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES / "network_visualization.png", dpi=300, bbox_inches="tight")
    plt.close()

    top = centrality.head(12).sort_values("pagerank")
    plt.figure(figsize=(8, 5.5))
    plt.barh(top["developer"], top["pagerank"])
    plt.xlabel("PageRank")
    plt.title("Top Developers by PageRank")
    plt.tight_layout()
    plt.savefig(FIGURES / "top_pagerank.png", dpi=300)
    plt.close()

    if not predictions.empty:
        plot_df = predictions.head(12).copy()
        plot_df["pair"] = plot_df["developer_1"] + " - " + plot_df["developer_2"]
        plot_df = plot_df.sort_values("combined_score")
        plt.figure(figsize=(9, 6))
        plt.barh(plot_df["pair"], plot_df["combined_score"])
        plt.xlabel("Combined normalized score")
        plt.title("Top Structurally Likely Future Collaborations")
        plt.tight_layout()
        plt.savefig(FIGURES / "top_link_predictions.png", dpi=300, bbox_inches="tight")
        plt.close()


def run_project() -> dict:
    token = request_token()
    repositories, contributors = collect_data(token)
    graph = build_graph(contributors)
    summary, centrality, partition = analyze(graph)
    predictions = predict_links(graph)
    create_figures(graph, centrality, partition, predictions)

    print("\nPROJECT COMPLETED SUCCESSFULLY")
    print(f"Repositories: {len(repositories)}")
    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")
    return {
        "repositories": repositories,
        "contributors": contributors,
        "graph": graph,
        "summary": summary,
        "centrality": centrality,
        "predictions": predictions,
    }


if __name__ == "__main__":
    run_project()
