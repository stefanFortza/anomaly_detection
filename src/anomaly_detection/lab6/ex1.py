# %%
import networkx as nx
import numpy as np
import numpy.random
from sklearn.linear_model import LinearRegression

# %%


def store_egonet_features(G: nx.Graph) -> None:
    nodes = list(G.nodes())
    A = nx.to_scipy_sparse_array(
        G, nodelist=nodes, weight="weight", format="csr", dtype=np.float64
    )

    indptr = A.indptr
    indices = A.indices
    node_attrs = {}

    for i, node in enumerate(nodes):
        nbrs = indices[indptr[i] : indptr[i + 1]]
        nbrs_no_self = nbrs[nbrs != i]
        n_i = len(nbrs_no_self)

        ego_nodes = np.append(nbrs_no_self, i)

        sub_adj = A[ego_nodes][:, ego_nodes].toarray()

        # self loops
        diag_sum_edges = np.count_nonzero(np.diag(sub_adj))
        # the rest of the edges
        off_diag_edges = (np.count_nonzero(sub_adj) - diag_sum_edges) // 2
        e_i = int(diag_sum_edges + off_diag_edges)

        diag_sum_w = np.trace(sub_adj)
        off_diag_w = (np.sum(sub_adj) - diag_sum_w) / 2.0
        w_i = float(diag_sum_w + off_diag_w)

        if e_i == 0:
            lambda_w = 0.0
        else:
            vals, _ = np.linalg.eigh(sub_adj)
            lambda_w = float(vals[-1])

        node_attrs[node] = {
            "Ni": int(n_i),
            "Ei": e_i,
            "Wi": w_i,
            "lambda_w": lambda_w,
        }

    nx.set_node_attributes(G, node_attrs)


def run():
    data = np.loadtxt("src/anomaly_detection/lab6/ca-AstroPh.txt", dtype=int)
    print(data.shape)

    G = nx.Graph()
    for u, v in data.tolist():
        if G.has_edge(u, v):
            G[u][v]["weight"] += 1
        else:
            G.add_edge(u, v, weight=1)

    store_egonet_features(G)

    N: dict[int, int] = nx.get_node_attributes(G, "Ni")
    neighbors = np.array(list(N.values()))
    neighbors = neighbors.reshape((-1, 1))
    neighbors = np.log(neighbors)

    E: dict[int, int] = nx.get_node_attributes(G, "Ei")
    edge_count = np.array(list(E.values()))
    edge_count = edge_count.reshape((-1, 1))
    edge_count = np.log(edge_count)

    model = LinearRegression()
    model.fit(neighbors, edge_count)
    print(model.coef_)


if __name__ == "__main__":
    run()
