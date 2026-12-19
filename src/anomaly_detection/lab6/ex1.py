# %% Importuri și funcții de bază
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler


def load_weighted_graph(filepath: str | Path) -> nx.Graph:
    edges = np.loadtxt(filepath, dtype=np.int64, max_rows=1500)
    if edges.ndim == 1:
        edges = edges.reshape(1, -1)

    undirected_edges = np.sort(edges, axis=1)
    unique_edges, counts = np.unique(undirected_edges, axis=0, return_counts=True)

    graph = nx.Graph()
    graph.add_weighted_edges_from(
        zip(unique_edges[:, 0].tolist(), unique_edges[:, 1].tolist(), counts.tolist())
    )
    return graph


def extract_egonet_features(G: nx.Graph) -> None:
    nodes = list(G.nodes())
    adjacency = nx.to_scipy_sparse_array(
        G, nodelist=nodes, weight="weight", format="csr", dtype=np.float64
    )

    node_attributes: dict[int, dict[str, int | float]] = {}

    for index, node in enumerate(nodes):
        start, end = adjacency.indptr[index], adjacency.indptr[index + 1]
        neighbors = adjacency.indices[start:end]
        neighbors = neighbors[neighbors != index]
        ego_nodes = np.append(neighbors, index)

        ego_adjacency = adjacency[ego_nodes][:, ego_nodes].toarray()

        diagonal_edges = np.count_nonzero(np.diag(ego_adjacency))
        off_diagonal_edges = (np.count_nonzero(ego_adjacency) - diagonal_edges) // 2
        e_i = int(diagonal_edges + off_diagonal_edges)

        diagonal_weight = float(np.trace(ego_adjacency))
        off_diagonal_weight = (float(ego_adjacency.sum()) - diagonal_weight) / 2.0
        w_i = diagonal_weight + off_diagonal_weight

        if e_i == 0:
            lambda_w = 0.0
        else:
            eigenvalues, _ = np.linalg.eigh(ego_adjacency)
            lambda_w = float(eigenvalues[-1])

        node_attributes[node] = {
            "Ni": len(neighbors),
            "Ei": e_i,
            "Wi": w_i,
            "lambda_w": lambda_w,
        }

    nx.set_node_attributes(G, node_attributes)


def compute_oddball_scores(G: nx.Graph) -> dict[int, float]:
    nodes = list(G.nodes())
    neighbor_counts = np.array([G.nodes[n]["Ni"] for n in nodes], dtype=np.float64)
    edge_counts = np.array([G.nodes[n]["Ei"] for n in nodes], dtype=np.float64)

    valid_mask = (neighbor_counts > 0) & (edge_counts > 0)
    scores = np.zeros(len(nodes), dtype=np.float64)

    log_x = np.log(neighbor_counts[valid_mask]).reshape(-1, 1)
    log_y = np.log(edge_counts[valid_mask])

    model = LinearRegression().fit(log_x, log_y)
    predicted_edge_counts = np.exp(model.predict(log_x)).ravel()

    valid_edges = edge_counts[valid_mask]
    numerator = np.maximum(valid_edges, predicted_edge_counts)
    denominator = np.minimum(valid_edges, predicted_edge_counts)
    ratio = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )
    scores[valid_mask] = ratio * np.log(
        np.abs(valid_edges - predicted_edge_counts) + 1.0
    )

    return {int(node): float(score) for node, score in zip(nodes, scores, strict=True)}


# %%
DATA_PATH = Path("ca-AstroPh.txt")
graph = load_weighted_graph(DATA_PATH)
print(f"Nodes: {len(graph.nodes())}, Edges: {len(graph.edges())}")

# %%
extract_egonet_features(graph)

# %%
scores = compute_oddball_scores(graph)
sorted_anomalies = sorted(scores.items(), key=lambda x: x[1], reverse=True)
top_10_nodes = {node for node, _ in sorted_anomalies[:10]}

for rank, (node, score) in enumerate(sorted_anomalies[:10], start=1):
    print(f"{rank:2d}. Nod {node}: {score:.4f}")

# %% 3.
node_colors = ["red" if node in top_10_nodes else "blue" for node in graph.nodes()]
nx.draw(graph, node_color=node_colors)

# %% 4.

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)

nodes = list(graph.nodes())
neighbor_counts = np.array([graph.nodes[n]["Ni"] for n in nodes], dtype=np.float64)
edge_counts = np.array([graph.nodes[n]["Ei"] for n in nodes], dtype=np.float64)
features = np.column_stack((neighbor_counts, edge_counts))

lof.fit(features)

scaler = MinMaxScaler()
oddball_scores = np.array([scores[n] for n in nodes])
lof_scores = -lof.negative_outlier_factor_
norm_oddball = scaler.fit_transform(oddball_scores.reshape(-1, 1)).ravel()
norm_lof = scaler.fit_transform(lof_scores.reshape(-1, 1)).ravel()

final_scores = norm_oddball + norm_lof

final_scores_dict = {node: score for node, score in zip(nodes, final_scores)}
sorted_anomalies = sorted(final_scores_dict.items(), key=lambda x: x[1], reverse=True)
top_10_nodes = {node for node, _ in sorted_anomalies[:10]}

for rank, (node, score) in enumerate(sorted_anomalies[:10], start=1):
    print(f"{rank:2d}. Nod {node}: {score:.4f}")

node_colors = ["red" if node in top_10_nodes else "blue" for node in graph.nodes()]
nx.draw(graph, node_color=node_colors)
