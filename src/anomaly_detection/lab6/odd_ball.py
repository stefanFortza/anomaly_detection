import networkx as nx
import numpy as np
from sklearn.linear_model import LinearRegression


class OddBall:
    def __init__(self, x_feat: str = "Ni", y_feat: str = "Ei"):
        self.x_feat = x_feat
        self.y_feat = y_feat
        self.reg = LinearRegression()

    @staticmethod
    def _extract_features(G: nx.Graph) -> tuple[list, dict[str, np.ndarray]]:
        nodes = list(G.nodes())
        adj = nx.to_scipy_sparse_array(
            G, nodelist=nodes, weight="weight", format="csr", dtype=np.float64
        )
        n = len(nodes)
        ni = np.zeros(n, dtype=np.float64)
        ei = np.zeros(n, dtype=np.float64)
        wi = np.zeros(n, dtype=np.float64)

        for i in range(n):
            start, end = adj.indptr[i], adj.indptr[i + 1]
            neighbors = adj.indices[start:end]
            neighbors = neighbors[neighbors != i]
            ego_nodes = np.append(neighbors, i)
            sub = adj[ego_nodes][:, ego_nodes]

            diag = np.count_nonzero(sub.diagonal())
            off_diag = (sub.nnz - diag) // 2
            ni[i] = len(neighbors)
            ei[i] = diag + off_diag

            diag_w = float(sub.diagonal().sum())
            off_diag_w = (float(sub.sum()) - diag_w) / 2.0
            wi[i] = diag_w + off_diag_w

        return nodes, {"Ni": ni, "Ei": ei, "Wi": wi}

    def fit(self, G: nx.Graph) -> "OddBall":
        _, feats = self._extract_features(G)
        x, y = feats[self.x_feat], feats[self.y_feat]
        mask = (x > 0) & (y > 0)
        self.reg.fit(np.log(x[mask]).reshape(-1, 1), np.log(y[mask]))
        return self

    def predict_scores(self, G: nx.Graph) -> dict:
        nodes, feats = self._extract_features(G)
        x, y = feats[self.x_feat], feats[self.y_feat]
        mask = (x > 0) & (y > 0)
        scores = np.zeros(len(nodes), dtype=np.float64)

        y_true = y[mask]
        y_pred = np.exp(self.reg.predict(np.log(x[mask]).reshape(-1, 1)))

        ratio = np.maximum(y_true, y_pred) / np.minimum(y_true, y_pred)
        scores[mask] = ratio * np.log(np.abs(y_true - y_pred) + 1.0)

        return {node: float(score) for node, score in zip(nodes, scores)}
