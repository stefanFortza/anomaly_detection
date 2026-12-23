# %%
import random

import networkx as nx
import numpy as np

from anomaly_detection.lab6.odd_ball import OddBall

# %%
graph1 = nx.random_regular_graph(3, 100)
graph2 = nx.connected_caveman_graph(10, 20)

graph = nx.union(graph1, graph2, rename=("reg-", "cav-"))

# %%
reg_nodes = [node for node in graph.nodes() if node.startswith("reg-")]
cav_nodes = [node for node in graph.nodes() if node.startswith("cav-")]

num_random_edges = 1
for _ in range(num_random_edges):
    u = random.choice(reg_nodes)
    v = random.choice(cav_nodes)
    graph.add_edge(u, v)

assert nx.is_connected(graph)

nx.draw(graph, with_labels=True)


# %%
model = OddBall().fit(graph)
scores = model.predict_scores(graph)

top_10 = {n for n, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]}

for rank, (node, score) in enumerate(
    sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10], start=1
):
    print(f"{rank:2d}. {node}: {score:.4f}")

colors = ["red" if n in top_10 else "blue" for n in graph.nodes()]
nx.draw(graph, node_color=colors, node_size=40)
# %%
