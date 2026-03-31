import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(__file__))

from graph_builder import build_sample_web_graph, compute_pagerank, WELL_KNOWN_DOMAINS
from robots_checker import RobotsChecker
from crawl_prioritizer import CrawlPrioritizer
from pagerank_analysis import load_scores, compute_statistics, load_residuals

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")


def experiment_1_sample_graph():
    print("=" * 60)
    print("EXPERIMENT 1: Sample Web Graph Crawl Prioritization")
    print("=" * 60)

    graph, categories = build_sample_web_graph()
    scores = compute_pagerank(graph)

    print(f"\nGraph: {len(graph)} URLs")
    print(f"Categories: {set(categories.values())}")

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 15 URLs by PageRank:")
    for i, (url, score) in enumerate(sorted_scores[:15]):
        cat = categories.get(url, "unknown")
        print(f"  {i+1:2d}. [{cat:15s}] {score:.6f}  {url}")

    prioritizer = CrawlPrioritizer(graph, scores)
    print("\n--- Without robots.txt checking ---")
    top_k = prioritizer.get_top_k(15, checker=None, filter_blocked=False)
    print("\nTop 15 by composite heuristic:")
    for i, (url, comp_score, breakdown) in enumerate(top_k):
        cat = categories.get(url, "unknown")
        print(f"  {i+1:2d}. [{cat:15s}] composite={comp_score:.4f} "
              f"auth={breakdown['authority']:.3f} "
              f"hub={breakdown['hub']:.3f} "
              f"content={breakdown['content']:.1f}  {url}")

    print("\n--- With robots.txt checking (fetching live data) ---")
    checker = RobotsChecker(user_agent="GPTBot", timeout=5)
    top_k_filtered = prioritizer.get_top_k(15, checker=checker, filter_blocked=True)
    print("\nTop 15 by composite heuristic (GPTBot-allowed only):")
    for i, (url, comp_score, breakdown) in enumerate(top_k_filtered):
        cat = categories.get(url, "unknown")
        allowed = "ALLOW" if breakdown["compliance"] else "BLOCK"
        print(f"  {i+1:2d}. [{cat:15s}] [{allowed}] composite={comp_score:.4f}  {url}")

    methods = prioritizer.get_top_k_by_method(10, checker=checker)

    results = {
        "graph_size": len(graph),
        "pagerank_scores": {url: float(s) for url, s in sorted_scores},
        "categories": categories,
        "top_k_composite": [
            {"url": u, "score": float(s), "breakdown": {k: float(v) if v is not None else None for k, v in b.items()}}
            for u, s, b in top_k
        ],
    }
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "experiment1_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return graph, scores, categories, checker, methods


def experiment_2_robots_analysis(checker=None):
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Real-World robots.txt Analysis")
    print("=" * 60)

    if checker is None:
        checker = RobotsChecker(user_agent="GPTBot", timeout=5)

    domains = WELL_KNOWN_DOMAINS
    print(f"\nAnalyzing {len(domains)} well-known domains...")

    results = checker.get_blocking_summary(domains, delay_between=0.3)

    total = len(results)
    gptbot_blocked = sum(1 for r in results if not r["gptbot_allowed"])
    any_ai_blocked = sum(1 for r in results if r["blocks_any_ai"])
    all_ai_blocked = sum(1 for r in results if r["blocks_all_ai"])

    print(f"\nResults ({total} domains):")
    print(f"  GPTBot blocked:      {gptbot_blocked}/{total} ({gptbot_blocked/total*100:.1f}%)")
    print(f"  Any AI bot blocked:  {any_ai_blocked}/{total} ({any_ai_blocked/total*100:.1f}%)")
    print(f"  All AI bots blocked: {all_ai_blocked}/{total} ({all_ai_blocked/total*100:.1f}%)")

    print("\nPer-site breakdown:")
    print(f"  {'Domain':<35s} {'GPTBot':>8s} {'ChatGPT':>8s} {'Google-X':>8s} {'CCBot':>8s} {'Anthro':>8s}")
    print("  " + "-" * 75)
    for r in results:
        domain = r["domain"].replace("https://", "").replace("http://", "")[:33]
        crawlers = r["all_crawlers"]
        def status(allowed):
            return "ALLOW" if allowed else "BLOCK"
        print(f"  {domain:<35s} "
              f"{status(crawlers.get('GPTBot', True)):>8s} "
              f"{status(crawlers.get('ChatGPT-User', True)):>8s} "
              f"{status(crawlers.get('Google-Extended', True)):>8s} "
              f"{status(crawlers.get('CCBot', True)):>8s} "
              f"{status(crawlers.get('anthropic-ai', True)):>8s}")

    serializable = []
    for r in results:
        sr = dict(r)
        serializable.append(sr)

    with open(os.path.join(OUTPUT_DIR, "experiment2_robots.json"), "w") as f:
        json.dump(serializable, f, indent=2)

    return results


def experiment_3_heuristic_comparison(graph, scores, categories, checker):
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Heuristic Comparison")
    print("=" * 60)

    prioritizer = CrawlPrioritizer(graph, scores)
    methods = prioritizer.get_top_k_by_method(10, checker=checker)

    for method_name, results in methods.items():
        print(f"\n--- {method_name} ---")
        for i, item in enumerate(results[:10]):
            url = item[0]
            score = item[1]
            cat = categories.get(url, "unknown")
            if checker:
                allowed = "ALLOW" if checker.is_allowed(url) else "BLOCK"
            else:
                allowed = "N/A"
            print(f"  {i+1:2d}. [{allowed}] [{cat:15s}] score={score:.4f}  {url}")

    print("\n--- Method Comparison Metrics ---")
    for method_name, results in methods.items():
        urls = [item[0] for item in results[:10]]
        crawlable = sum(1 for u in urls if checker.is_allowed(u))
        avg_content = sum(prioritizer.content_signal_score(u) for u in urls) / max(len(urls), 1)
        import urllib.parse
        unique_domains = len(set(urllib.parse.urlparse(u).netloc for u in urls))

        print(f"  {method_name:25s}: crawlable={crawlable}/10, "
              f"avg_content={avg_content:.2f}, unique_domains={unique_domains}")

    comparison = {}
    for method_name, results in methods.items():
        comparison[method_name] = [
            {"url": item[0], "score": float(item[1])}
            for item in results[:10]
        ]
    with open(os.path.join(OUTPUT_DIR, "experiment3_comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    return methods


def experiment_4_scale_analysis():
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Scale Analysis")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), "..", "output")

    datasets = {
        "10k": "pagerank_10k_power.csv",
        "full": "pagerank_full.csv",
    }

    all_stats = {}
    for name, filename in datasets.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"  [skip] {filename} not found")
            continue

        df = load_scores(path)
        stats = compute_statistics(df)
        all_stats[name] = stats

        print(f"\n--- {name} dataset ---")
        print(f"  Nodes:         {stats['num_nodes']:,}")
        print(f"  Sum:           {stats['sum']:.6f}")
        print(f"  Mean:          {stats['mean']:.8f}")
        print(f"  Median:        {stats['median']:.8f}")
        print(f"  Max:           {stats['max']:.8f}")
        print(f"  Std:           {stats['std']:.8f}")
        print(f"  Gini coeff:    {stats['gini']:.4f}")
        print(f"  Top-1 share:   {stats['top1_pct']:.2f}%")
        print(f"  Top-10 share:  {stats['top10_pct']:.2f}%")
        print(f"  Top-100 share: {stats['top100_pct']:.2f}%")

    with open(os.path.join(OUTPUT_DIR, "experiment4_stats.json"), "w") as f:
        json.dump(all_stats, f, indent=2)

    return all_stats


def experiment_5_weight_sensitivity(graph, scores, categories, checker):
    print("\n" + "=" * 60)
    print("EXPERIMENT 5: Weight Sensitivity Analysis")
    print("=" * 60)

    import urllib.parse

    configs = {
        "authority_heavy": {"authority": 0.70, "compliance": 0.10, "content": 0.10, "diversity": 0.05, "hub": 0.05},
        "compliance_heavy": {"authority": 0.20, "compliance": 0.50, "content": 0.10, "diversity": 0.10, "hub": 0.10},
        "content_heavy": {"authority": 0.20, "compliance": 0.15, "content": 0.45, "diversity": 0.10, "hub": 0.10},
        "balanced": {"authority": 0.40, "compliance": 0.25, "content": 0.15, "diversity": 0.10, "hub": 0.10},
        "diversity_heavy": {"authority": 0.20, "compliance": 0.15, "content": 0.10, "diversity": 0.45, "hub": 0.10},
        "equal": {"authority": 0.20, "compliance": 0.20, "content": 0.20, "diversity": 0.20, "hub": 0.20},
    }

    results = {}
    baseline_urls = None

    for config_name, weights in configs.items():
        prioritizer = CrawlPrioritizer(graph, scores, weights=weights)
        top_k = prioritizer.get_top_k(10, checker=checker, filter_blocked=True)
        urls = [u for u, s, b in top_k]
        avg_authority = sum(b["authority"] for u, s, b in top_k) / max(len(top_k), 1)
        avg_content = sum(b["content"] for u, s, b in top_k) / max(len(top_k), 1)
        unique_domains = len(set(urllib.parse.urlparse(u).netloc for u in urls))

        if config_name == "balanced":
            baseline_urls = set(urls)

        results[config_name] = {
            "weights": weights,
            "top_10_urls": urls,
            "avg_authority": avg_authority,
            "avg_content": avg_content,
            "unique_domains": unique_domains,
            "overlap_with_balanced": len(set(urls) & baseline_urls) if baseline_urls else None,
        }

        print(f"\n--- {config_name} ---")
        print(f"  Weights: {weights}")
        print(f"  Avg authority: {avg_authority:.3f}, Avg content: {avg_content:.2f}, Domains: {unique_domains}")
        for i, (url, sc, bd) in enumerate(top_k[:5]):
            cat = categories.get(url, "unknown")
            print(f"  {i+1}. [{cat}] {url}")

    config_names = list(results.keys())
    overlap_matrix = []
    for c1 in config_names:
        row = []
        for c2 in config_names:
            s1 = set(results[c1]["top_10_urls"])
            s2 = set(results[c2]["top_10_urls"])
            row.append(len(s1 & s2))
        overlap_matrix.append(row)

    results["_overlap_matrix"] = overlap_matrix
    results["_config_names"] = config_names

    with open(os.path.join(OUTPUT_DIR, "experiment5_sensitivity.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def experiment_6_crawl_budget(graph, scores, checker):
    print("\n" + "=" * 60)
    print("EXPERIMENT 6: Crawl Budget Analysis")
    print("=" * 60)

    import urllib.parse

    budget_sizes = [5, 10, 15, 20, 25, 30]
    prioritizer = CrawlPrioritizer(graph, scores)

    results = {"budget_sizes": budget_sizes, "methods": {}}

    for method_label, use_composite, filter_blocked in [
        ("pure_pagerank", False, False),
        ("pagerank_filtered", False, True),
        ("composite", True, False),
        ("composite_filtered", True, True),
    ]:
        crawlable_at_k = []
        content_quality_at_k = []
        domain_diversity_at_k = []
        wasted_at_k = []

        for k in budget_sizes:
            if use_composite:
                top = prioritizer.get_top_k(k, checker=checker, filter_blocked=filter_blocked)
                urls = [u for u, s, b in top]
            else:
                sorted_urls = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                if filter_blocked:
                    sorted_urls = [(u, s) for u, s in sorted_urls if checker.is_allowed(u)]
                urls = [u for u, s in sorted_urls[:k]]

            crawlable = sum(1 for u in urls if checker.is_allowed(u))
            wasted = len(urls) - crawlable
            avg_content = sum(prioritizer.content_signal_score(u) for u in urls) / max(len(urls), 1)
            unique_domains = len(set(urllib.parse.urlparse(u).netloc for u in urls))

            crawlable_at_k.append(crawlable)
            wasted_at_k.append(wasted)
            content_quality_at_k.append(round(avg_content, 3))
            domain_diversity_at_k.append(unique_domains)

        results["methods"][method_label] = {
            "crawlable": crawlable_at_k,
            "wasted": wasted_at_k,
            "content_quality": content_quality_at_k,
            "domain_diversity": domain_diversity_at_k,
        }

        print(f"\n--- {method_label} ---")
        for i, k in enumerate(budget_sizes):
            print(f"  Budget={k}: crawlable={crawlable_at_k[i]}, "
                  f"wasted={wasted_at_k[i]}, content={content_quality_at_k[i]:.2f}, "
                  f"domains={domain_diversity_at_k[i]}")

    with open(os.path.join(OUTPUT_DIR, "experiment6_budget.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    graph, scores, categories, checker, methods = experiment_1_sample_graph()
    robots_results = experiment_2_robots_analysis(checker)
    methods = experiment_3_heuristic_comparison(graph, scores, categories, checker)
    scale_stats = experiment_4_scale_analysis()
    sensitivity = experiment_5_weight_sensitivity(graph, scores, categories, checker)
    budget = experiment_6_crawl_budget(graph, scores, checker)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {OUTPUT_DIR}")

    return {
        "graph": graph,
        "scores": scores,
        "categories": categories,
        "checker": checker,
        "robots_results": robots_results,
        "methods": methods,
        "scale_stats": scale_stats,
        "sensitivity": sensitivity,
        "budget": budget,
    }


if __name__ == "__main__":
    run_all()
