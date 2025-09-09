import matplotlib.pyplot as plt
import networkx as nx

# Parameters
ns = [7, 12, 15, 23]
p = 0.5
seed = 420

# Loop over the four graph sizes
for i, n in enumerate(ns):
    # Create the graph (pick whichever model you want)
    # G = nx.erdos_renyi_graph(n=n, p=0.5, seed=seed + i)
    G = nx.random_regular_graph(d=4, n=n, seed=seed + i)
    # G = nx.watts_strogatz_graph(n=n, k=2, p=0.3, seed=seed + i)
    # G = nx.barabasi_albert_graph(n=n, m=3, seed=seed + i)

    # Layout
    pos = nx.spring_layout(G, seed=42 + i)

    # Create a new figure for each graph
    plt.figure(figsize=(6, 6))
    nx.draw(
        G,
        pos=pos,
        with_labels=False,
        node_size=60,
        node_color="skyblue",
        edge_color="gray",
    )
    plt.title(f"n = {n}", fontsize=14)
    plt.xticks([])
    plt.yticks([])

    # Save each figure with a unique name
    plt.savefig(f"figures/RR_n={n}.pdf", format="pdf")
    plt.close()  # close to avoid overlapping figures
