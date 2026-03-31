import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json
import os
import sys
import networkx as nx

sys.path.insert(0, os.path.dirname(__file__))
from pagerank_analysis import load_scores, compute_statistics, load_residuals

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#F44336", "#9C27B0",
          "#00BCD4", "#795548", "#607D8B"]


def plot_pagerank_distribution():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    datasets = [
        ("pagerank_10k_power.csv", "Web-Google 10k", axes[0]),
        ("pagerank_full.csv", "Web-Google Full (875k)", axes[1]),
    ]

    for filename, title, ax in datasets:
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            ax.text(0.5, 0.5, "Data not found", transform=ax.transAxes, ha="center")
            continue

        df = load_scores(path)
        scores = df["pagerank"].values
        scores = scores[scores > 0]
        log_scores = np.log10(scores)
        ax.hist(log_scores, bins=80, color=COLORS[0], alpha=0.7, edgecolor="white")
        ax.set_xlabel("log10(PageRank Score)")
        ax.set_ylabel("Number of Nodes")
        ax.set_title(f"PageRank Distribution — {title}")

        stats = compute_statistics(df)
        textstr = (f"Nodes: {stats['num_nodes']:,}\n"
                   f"Gini: {stats['gini']:.3f}\n"
                   f"Top-10 share: {stats['top10_pct']:.1f}%")
        ax.text(0.97, 0.97, textstr, transform=ax.transAxes,
                verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
                fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "pagerank_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_convergence_from_cpp():
    fig, ax = plt.subplots(figsize=(8, 5))

    residual_files = [
        ("pagerank_10k_power_residuals.csv", "10k dataset"),
        ("pagerank_full_residuals.csv", "Full dataset (875k)"),
    ]

    for i, (filename, label) in enumerate(residual_files):
        path = os.path.join(OUTPUT_DIR, filename)
        if not os.path.exists(path):
            continue
        df = load_residuals(path)
        ax.semilogy(df["iteration"], df["residual"],
                    label=label, color=COLORS[i], linewidth=2)

    ax.axhline(y=1e-8, color="gray", linestyle="--", alpha=0.5, label="Tolerance (1e-8)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 Residual (log scale)")
    ax.set_title("Power Iteration Convergence (p=0.85)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(FIGURES_DIR, "convergence_cpp.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_robots_compliance():
    results_path = os.path.join(OUTPUT_DIR, "experiment2_robots.json")
    if not os.path.exists(results_path):
        print("[skip] experiment2_robots.json not found")
        return

    with open(results_path) as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    crawler_names = ["GPTBot", "ChatGPT-User", "Google-Extended", "CCBot", "anthropic-ai"]
    block_rates = []
    for crawler in crawler_names:
        blocked = sum(1 for r in results if not r["all_crawlers"].get(crawler, True))
        block_rates.append(blocked / len(results) * 100)

    bars = ax.bar(range(len(crawler_names)), block_rates, color=COLORS[:len(crawler_names)])
    ax.set_xticks(range(len(crawler_names)))
    ax.set_xticklabels(crawler_names, rotation=30, ha="right")
    ax.set_ylabel("% of Sites Blocking")
    ax.set_title("AI Crawler Blocking Rates")
    ax.set_ylim(0, 100)

    for bar, rate in zip(bars, block_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{rate:.0f}%", ha="center", va="bottom", fontsize=10)

    # blocking rate by authority tier
    ax = axes[1]
    n = len(results)
    tier_size = n // 3
    tiers = {
        "High Authority\n(top third)": results[:tier_size],
        "Mid Authority\n(middle third)": results[tier_size:2*tier_size],
        "Lower Authority\n(bottom third)": results[2*tier_size:],
    }

    tier_names = list(tiers.keys())
    gptbot_rates = []
    any_ai_rates = []
    for tier_name, tier_results in tiers.items():
        gptbot_blocked = sum(1 for r in tier_results if not r["gptbot_allowed"])
        any_blocked = sum(1 for r in tier_results if r["blocks_any_ai"])
        gptbot_rates.append(gptbot_blocked / max(len(tier_results), 1) * 100)
        any_ai_rates.append(any_blocked / max(len(tier_results), 1) * 100)

    x = np.arange(len(tier_names))
    width = 0.35
    ax.bar(x - width/2, gptbot_rates, width, label="GPTBot blocked", color=COLORS[0])
    ax.bar(x + width/2, any_ai_rates, width, label="Any AI blocked", color=COLORS[1])
    ax.set_xticks(x)
    ax.set_xticklabels(tier_names)
    ax.set_ylabel("% of Sites Blocking")
    ax.set_title("AI Blocking by Authority Tier")
    ax.set_ylim(0, 100)
    ax.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "robots_compliance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_heuristic_comparison():
    results_path = os.path.join(OUTPUT_DIR, "experiment3_comparison.json")
    if not os.path.exists(results_path):
        print("[skip] experiment3_comparison.json not found")
        return

    with open(results_path) as f:
        comparison = json.load(f)

    exp1_path = os.path.join(OUTPUT_DIR, "experiment1_results.json")
    categories = {}
    if os.path.exists(exp1_path):
        with open(exp1_path) as f:
            exp1 = json.load(f)
            categories = exp1.get("categories", {})

    fig, ax = plt.subplots(figsize=(12, 6))

    methods = list(comparison.keys())
    all_urls = []
    for method in methods:
        for item in comparison[method]:
            url = item["url"]
            if url not in all_urls:
                all_urls.append(url)

    presence = np.zeros((len(all_urls), len(methods)))
    for j, method in enumerate(methods):
        method_urls = [item["url"] for item in comparison[method]]
        for i, url in enumerate(all_urls):
            if url in method_urls:
                rank = method_urls.index(url) + 1
                presence[i, j] = rank

    def shorten(url):
        url = url.replace("https://", "").replace("http://", "")
        if len(url) > 40:
            url = url[:37] + "..."
        return url

    short_urls = [shorten(u) for u in all_urls]
    method_labels = [m.replace("_", "\n") for m in methods]

    masked = np.ma.masked_where(presence == 0, presence)
    cmap = plt.cm.YlOrRd_r
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=1, vmax=10)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(method_labels, fontsize=9)
    ax.set_yticks(range(len(all_urls)))
    ax.set_yticklabels(short_urls, fontsize=7)
    ax.set_title("URL Rankings Across Different Methods (darker = higher rank)")

    for i in range(len(all_urls)):
        for j in range(len(methods)):
            if presence[i, j] > 0:
                ax.text(j, i, f"{int(presence[i, j])}", ha="center", va="center",
                        fontsize=8, color="black")

    plt.colorbar(im, ax=ax, label="Rank (1=best)", shrink=0.8)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "heuristic_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_crawl_yield():
    results_path = os.path.join(OUTPUT_DIR, "experiment3_comparison.json")
    robots_path = os.path.join(OUTPUT_DIR, "experiment2_robots.json")
    if not os.path.exists(results_path):
        print("[skip] experiment3_comparison.json not found")
        return

    with open(results_path) as f:
        comparison = json.load(f)

    robots_data = {}
    if os.path.exists(robots_path):
        with open(robots_path) as f:
            robots_results = json.load(f)
            for r in robots_results:
                robots_data[r["domain"]] = r["gptbot_allowed"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    methods = list(comparison.keys())
    method_labels = [m.replace("_", " ").title() for m in methods]

    ax = axes[0]
    import urllib.parse
    domain_counts = []
    for method in methods:
        urls = [item["url"] for item in comparison[method]]
        domains = set(urllib.parse.urlparse(u).netloc for u in urls)
        domain_counts.append(len(domains))

    bars = ax.bar(range(len(methods)), domain_counts, color=COLORS[:len(methods)])
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(method_labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Unique Domains")
    ax.set_title("Domain Diversity in Top-10")
    for bar, count in zip(bars, domain_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha="center", va="bottom")

    ax = axes[1]
    crawlable_counts = []
    blocked_counts = []
    for method in methods:
        items = comparison[method]
        urls = [item["url"] for item in items]
        # Check if any have breakdown with compliance
        crawlable = 0
        for item in items:
            if isinstance(item, dict) and "breakdown" in item:
                if item["breakdown"].get("compliance") is not None:
                    if item["breakdown"]["compliance"] > 0:
                        crawlable += 1
                else:
                    crawlable += 1  # Unknown = assume crawlable
            else:
                crawlable += 1  # No breakdown = assume crawlable
        crawlable_counts.append(crawlable)
        blocked_counts.append(len(items) - crawlable)

    x = np.arange(len(methods))
    ax.bar(x, crawlable_counts, label="Crawlable", color=COLORS[2])
    ax.bar(x, blocked_counts, bottom=crawlable_counts, label="Blocked", color=COLORS[3])
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Number of URLs")
    ax.set_title("Crawlable vs Blocked in Top-10")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "crawl_yield_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_sample_graph():
    exp1_path = os.path.join(OUTPUT_DIR, "experiment1_results.json")
    if not os.path.exists(exp1_path):
        print("[skip] experiment1_results.json not found")
        return

    with open(exp1_path) as f:
        data = json.load(f)

    scores = data["pagerank_scores"]
    categories = data["categories"]

    G = nx.DiGraph()
    for item in data.get("top_k_composite", []):
        G.add_node(item["url"])

    for url in scores:
        G.add_node(url)

    from graph_builder import build_sample_web_graph
    graph, _ = build_sample_web_graph()
    for url, outlinks in graph.items():
        for target in outlinks:
            if target in graph:
                G.add_edge(url, target)

    cat_colors = {
        "encyclopedia": "#2196F3",
        "news": "#F44336",
        "government": "#4CAF50",
        "academic": "#FF9800",
        "tech_docs": "#9C27B0",
        "blogs_personal": "#00BCD4",
        "ecommerce": "#795548",
        "social": "#607D8B",
    }

    node_colors = [cat_colors.get(categories.get(n, ""), "#CCCCCC") for n in G.nodes()]
    node_sizes = [scores.get(n, 0.001) * 50000 for n in G.nodes()]

    fig, ax = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)

    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.2, edge_color="#CCCCCC",
                           arrows=True, arrowsize=8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.8, edgecolors="white")

    top_urls = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
    labels = {}
    for url, _ in top_urls:
        short = url.replace("https://", "").replace("http://", "")
        if len(short) > 25:
            short = short[:22] + "..."
        labels[url] = short
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7)

    legend_patches = [mpatches.Patch(color=c, label=cat)
                      for cat, c in cat_colors.items()]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=8)
    ax.set_title("Sample Web Graph (node size = PageRank, color = category)")
    ax.axis("off")

    path = os.path.join(FIGURES_DIR, "sample_web_graph.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_weight_sensitivity():
    results_path = os.path.join(OUTPUT_DIR, "experiment5_sensitivity.json")
    if not os.path.exists(results_path):
        print("[skip] experiment5_sensitivity.json not found")
        return

    with open(results_path) as f:
        results = json.load(f)

    config_names = results.get("_config_names", [])
    overlap_matrix = results.get("_overlap_matrix", [])

    if not config_names or not overlap_matrix:
        print("[skip] No sensitivity data")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    overlap_arr = np.array(overlap_matrix)
    display_names = [n.replace("_", "\n") for n in config_names]
    im = ax.imshow(overlap_arr, cmap="YlOrRd", vmin=0, vmax=10)
    ax.set_xticks(range(len(config_names)))
    ax.set_xticklabels(display_names, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(config_names)))
    ax.set_yticklabels(display_names, fontsize=8)
    ax.set_title("Top-10 Overlap Between Weight Configurations")
    for i in range(len(config_names)):
        for j in range(len(config_names)):
            ax.text(j, i, str(overlap_arr[i, j]), ha="center", va="center",
                    fontsize=10, color="black" if overlap_arr[i, j] > 5 else "black")
    plt.colorbar(im, ax=ax, label="Shared URLs in Top-10", shrink=0.8)

    ax = axes[1]
    configs_to_plot = [n for n in config_names if not n.startswith("_")]
    x = np.arange(len(configs_to_plot))
    auth_vals = [results[c]["avg_authority"] for c in configs_to_plot]
    content_vals = [results[c]["avg_content"] for c in configs_to_plot]
    domain_vals = [results[c]["unique_domains"] / 10.0 for c in configs_to_plot]  # Normalize to [0,1]

    width = 0.25
    ax.bar(x - width, auth_vals, width, label="Avg Authority", color=COLORS[0])
    ax.bar(x, content_vals, width, label="Avg Content Quality", color=COLORS[1])
    ax.bar(x + width, domain_vals, width, label="Domain Diversity (÷10)", color=COLORS[2])
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in configs_to_plot], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Score (0-1)")
    ax.set_title("Quality Metrics by Weight Configuration")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "weight_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_crawl_budget():
    results_path = os.path.join(OUTPUT_DIR, "experiment6_budget.json")
    if not os.path.exists(results_path):
        print("[skip] experiment6_budget.json not found")
        return

    with open(results_path) as f:
        results = json.load(f)

    budget_sizes = results["budget_sizes"]
    methods = results["methods"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    method_names = list(methods.keys())
    method_labels = [m.replace("_", " ").title() for m in method_names]

    ax = axes[0]
    for i, method in enumerate(method_names):
        ax.plot(budget_sizes, methods[method]["wasted"],
                label=method_labels[i], color=COLORS[i], linewidth=2, marker="o")
    ax.set_xlabel("Crawl Budget (pages)")
    ax.set_ylabel("Wasted Slots (blocked pages)")
    ax.set_title("Wasted Crawl Budget")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for i, method in enumerate(method_names):
        ax.plot(budget_sizes, methods[method]["content_quality"],
                label=method_labels[i], color=COLORS[i], linewidth=2, marker="o")
    ax.set_xlabel("Crawl Budget (pages)")
    ax.set_ylabel("Avg Content Quality Score")
    ax.set_title("Content Quality vs Budget")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    for i, method in enumerate(method_names):
        ax.plot(budget_sizes, methods[method]["domain_diversity"],
                label=method_labels[i], color=COLORS[i], linewidth=2, marker="o")
    ax.set_xlabel("Crawl Budget (pages)")
    ax.set_ylabel("Unique Domains")
    ax.set_title("Domain Diversity vs Budget")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "crawl_budget.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def generate_all_figures():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Generating figures...")
    plot_pagerank_distribution()
    plot_convergence_from_cpp()
    plot_robots_compliance()
    plot_heuristic_comparison()
    plot_crawl_yield()
    plot_sample_graph()
    plot_weight_sensitivity()
    plot_crawl_budget()
    print(f"\nAll figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
