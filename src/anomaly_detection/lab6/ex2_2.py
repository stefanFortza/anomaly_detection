# %%
import random

import networkx as nx
from networkx.classes.graph import Graph

from anomaly_detection.lab6.odd_ball import OddBall

# %%
graph1 = nx.random_regular_graph(3, 100)
graph2 = nx.random_regular_graph(5, 100)

graph: Graph = nx.union(graph1, graph2, rename=("reg-", "cav-"))

# %%
for u, v in graph.edges:
    graph.add_edge(u, v, weight=1)

random_nodes = random.sample(list(graph.nodes()), 2)

for node in random_nodes:
    ego = nx.ego_graph(graph, node, radius=1)
    for u, v in ego.edges():
        graph[u][v]["weight"] += 10

# %%
heavy_model = OddBall(x_feat="Ei", y_feat="Wi").fit(graph)
heavy_scores = heavy_model.predict_scores(graph)

top_4 = {
    n for n, _ in sorted(heavy_scores.items(), key=lambda x: x[1], reverse=True)[:4]
}

for rank, (node, score) in enumerate(
    sorted(heavy_scores.items(), key=lambda x: x[1], reverse=True)[:4], start=1
):
    print(f"{rank:2d}. {node}: {score:.4f}")

colors = ["red" if n in top_4 else "blue" for n in graph.nodes()]
nx.draw(graph, node_color=colors, node_size=40)
# %%
