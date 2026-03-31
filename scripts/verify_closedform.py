import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_toy_graph():
    #   A --> B --> C
    #   |         /
    #   v        v
    #   D <---- E
    G = nx.DiGraph()
    edges = [
        ("A", "B"), ("A", "D"),
        ("B", "C"),
        ("C", "E"),
        ("E", "D"), ("E", "A"),
    ]
    G.add_edges_from(edges)
    return G


def power_iteration_manual(G, p=0.85, tol=1e-10, max_iter=500):
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}

    # H is column-stochastic
    H = np.zeros((N, N))
    for u in nodes:
        out_neighbors = list(G.successors(u))
        if len(out_neighbors) > 0:
            for v in out_neighbors:
                H[node_idx[v], node_idx[u]] = 1.0 / len(out_neighbors)
        else:
            H[:, node_idx[u]] = 1.0 / N

    M = p * H + (1 - p) / N * np.ones((N, N))

    r = np.ones(N) / N
    residuals = []

    for _ in range(max_iter):
        r_new = M @ r
        res = np.sum(np.abs(r_new - r))
        residuals.append(res)
        r = r_new
        if res < tol:
            break

    return {nodes[i]: r[i] for i in range(N)}, residuals, H


def closed_form_solution(H, p, N):
    # r = (1-p)/N * (I - p*H)^{-1} * 1
    I = np.eye(N)
    A = I - p * H
    ones = np.ones(N)
    r = (1 - p) / N * np.linalg.solve(A, ones)
    return r


def plot_closed_vs_numerical(G):
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}

    pr_numerical, _, H = power_iteration_manual(G, p=0.85)
    pr_closed_vec = closed_form_solution(H, 0.85, N)
    pr_closed = {nodes[i]: pr_closed_vec[i] for i in range(N)}

    pr_nx = nx.pagerank(G, alpha=0.85, tol=1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    x = np.arange(N)
    width = 0.25
    vals_num = [pr_numerical[n] for n in nodes]
    vals_closed = [pr_closed[n] for n in nodes]
    vals_nx = [pr_nx[n] for n in nodes]

    ax.bar(x - width, vals_num, width, label="Power Iteration", color="#2196F3")
    ax.bar(x, vals_closed, width, label="Closed Form", color="#FF9800")
    ax.bar(x + width, vals_nx, width, label="NetworkX", color="#4CAF50")
    ax.set_xlabel("Node")
    ax.set_ylabel("PageRank Score")
    ax.set_title("PageRank: Three Methods Compared (p=0.85)")
    ax.set_xticks(x)
    ax.set_xticklabels(nodes)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    errors_closed = [abs(pr_numerical[n] - pr_closed[n]) for n in nodes]
    errors_nx = [abs(pr_numerical[n] - pr_nx[n]) for n in nodes]
    ax.bar(x - 0.15, errors_closed, 0.3, label="vs Closed Form", color="#FF9800")
    ax.bar(x + 0.15, errors_nx, 0.3, label="vs NetworkX", color="#4CAF50")
    ax.set_xlabel("Node")
    ax.set_ylabel("Absolute Error")
    ax.set_title("Error Relative to Power Iteration")
    ax.set_xticks(x)
    ax.set_xticklabels(nodes)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "closedform_vs_numerical.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    print("\nNode | Power Iter  | Closed Form | NetworkX    | MaxErr")
    print("-----|-------------|-------------|-------------|--------")
    for n in nodes:
        print(f"  {n}  | {pr_numerical[n]:.9f} | {pr_closed[n]:.9f} | {pr_nx[n]:.9f} | {max(errors_closed):.2e}")


def plot_convergence_vs_p(G):
    p_values = [0.50, 0.70, 0.85, 0.95, 0.99]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for p, color in zip(p_values, colors):
        _, residuals, _ = power_iteration_manual(G, p=p, tol=1e-12, max_iter=500)
        ax.semilogy(range(1, len(residuals) + 1), residuals,
                    label=f"p = {p}", color=color, linewidth=2)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 Residual (log scale)")
    ax.set_title("Convergence Speed vs Damping Factor p")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "convergence_vs_p.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_pagerank_vs_p(G):
    nodes = list(G.nodes())
    p_range = np.linspace(0.05, 0.99, 50)
    scores = {n: [] for n in nodes}

    for p in p_range:
        pr, _, _ = power_iteration_manual(G, p=p)
        for n in nodes:
            scores[n].append(pr[n])

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#F44336", "#9C27B0"]
    for i, n in enumerate(nodes):
        ax.plot(p_range, scores[n], label=f"Node {n}",
                color=colors[i % len(colors)], linewidth=2)

    ax.axvline(x=0.85, color="gray", linestyle="--", alpha=0.5, label="p=0.85 (typical)")
    ax.set_xlabel("Damping Factor p")
    ax.set_ylabel("PageRank Score")
    ax.set_title("PageRank Scores vs Damping Factor p")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "pagerank_vs_p.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    G = build_toy_graph()
    print(f"Toy graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Edges: {list(G.edges())}\n")

    plot_closed_vs_numerical(G)
    plot_convergence_vs_p(G)
    plot_pagerank_vs_p(G)
    print("\nAll verification plots generated.")
