import networkx as nx
import pandas as pd
import os


def build_sample_web_graph():
    urls_by_category = {
        "encyclopedia": [
            "https://en.wikipedia.org/wiki/PageRank",
            "https://en.wikipedia.org/wiki/Web_crawler",
            "https://en.wikipedia.org/wiki/Search_engine",
            "https://en.wikipedia.org/wiki/Google",
            "https://en.wikipedia.org/wiki/Machine_learning",
        ],
        "news": [
            "https://www.nytimes.com/",
            "https://www.bbc.com/news",
            "https://www.reuters.com/",
            "https://www.theguardian.com/",
            "https://edition.cnn.com/",
        ],
        "government": [
            "https://www.nasa.gov/",
            "https://www.nih.gov/",
            "https://www.cdc.gov/",
            "https://www.usa.gov/",
            "https://data.gov/",
        ],
        "academic": [
            "https://arxiv.org/",
            "https://scholar.google.com/",
            "https://www.nature.com/",
            "https://www.science.org/",
            "https://pubmed.ncbi.nlm.nih.gov/",
        ],
        "tech_docs": [
            "https://docs.python.org/3/",
            "https://developer.mozilla.org/en-US/",
            "https://stackoverflow.com/",
            "https://github.com/",
            "https://www.w3.org/",
        ],
        "blogs_personal": [
            "https://blog.google/",
            "https://openai.com/blog",
            "https://medium.com/",
            "https://dev.to/",
            "https://www.reddit.com/r/programming/",
        ],
        "ecommerce": [
            "https://www.amazon.com/",
            "https://www.ebay.com/",
            "https://www.etsy.com/",
            "https://www.walmart.com/",
            "https://www.alibaba.com/",
        ],
        "social": [
            "https://twitter.com/",
            "https://www.facebook.com/",
            "https://www.linkedin.com/",
            "https://www.instagram.com/",
            "https://www.youtube.com/",
        ],
    }

    categories = {}
    all_urls = []
    for cat, urls in urls_by_category.items():
        for url in urls:
            categories[url] = cat
            all_urls.append(url)

    graph = {url: [] for url in all_urls}

    wiki_urls = urls_by_category["encyclopedia"]
    for i, u in enumerate(wiki_urls):
        for j, v in enumerate(wiki_urls):
            if i != j:
                graph[u].append(v)
        graph[u].append("https://arxiv.org/")
        graph[u].append("https://scholar.google.com/")

    news_urls = urls_by_category["news"]
    for i, u in enumerate(news_urls):
        # Link to 2 other news sites
        graph[u].append(news_urls[(i + 1) % len(news_urls)])
        graph[u].append(news_urls[(i + 2) % len(news_urls)])
        graph[u].append("https://en.wikipedia.org/wiki/Google")
        graph[u].append("https://www.nasa.gov/")

    gov_urls = urls_by_category["government"]
    for i, u in enumerate(gov_urls):
        graph[u].append(gov_urls[(i + 1) % len(gov_urls)])
        graph[u].append("https://data.gov/")

    acad_urls = urls_by_category["academic"]
    for i, u in enumerate(acad_urls):
        graph[u].append(acad_urls[(i + 1) % len(acad_urls)])
        graph[u].append("https://en.wikipedia.org/wiki/Machine_learning")
        graph[u].append("https://www.nih.gov/")

    tech_urls = urls_by_category["tech_docs"]
    for i, u in enumerate(tech_urls):
        graph[u].append(tech_urls[(i + 1) % len(tech_urls)])
        graph[u].append("https://github.com/")
        graph[u].append("https://stackoverflow.com/")

    blog_urls = urls_by_category["blogs_personal"]
    for i, u in enumerate(blog_urls):
        graph[u].append("https://github.com/")
        graph[u].append("https://en.wikipedia.org/wiki/PageRank")
        graph[u].append(news_urls[i % len(news_urls)])

    ecom_urls = urls_by_category["ecommerce"]
    for i, u in enumerate(ecom_urls):
        graph[u].append(ecom_urls[(i + 1) % len(ecom_urls)])

    social_urls = urls_by_category["social"]
    for i, u in enumerate(social_urls):
        graph[u].append(news_urls[i % len(news_urls)])
        graph[u].append(blog_urls[i % len(blog_urls)])

    return graph, categories


def compute_pagerank(graph, damping=0.85):
    G = nx.DiGraph()
    for url, outlinks in graph.items():
        for target in outlinks:
            if target in graph:  # Only add edges to nodes in our graph
                G.add_edge(url, target)

    for url in graph:
        G.add_node(url)

    scores = nx.pagerank(G, alpha=damping)
    return scores


def load_cpp_pagerank(csv_path):
    df = pd.read_csv(csv_path)
    return dict(zip(df["node_id"], df["pagerank"]))


WELL_KNOWN_DOMAINS = [
    "https://en.wikipedia.org/",
    "https://www.nytimes.com/",
    "https://www.bbc.com/",
    "https://www.reuters.com/",
    "https://www.theguardian.com/",
    "https://edition.cnn.com/",
    "https://www.washingtonpost.com/",
    "https://www.nasa.gov/",
    "https://www.nih.gov/",
    "https://www.cdc.gov/",
    "https://arxiv.org/",
    "https://www.nature.com/",
    "https://www.science.org/",
    "https://github.com/",
    "https://stackoverflow.com/",
    "https://developer.mozilla.org/",
    "https://docs.python.org/",
    "https://www.w3.org/",
    "https://www.reddit.com/",
    "https://medium.com/",
    "https://www.forbes.com/",
    "https://techcrunch.com/",
    "https://arstechnica.com/",
    "https://www.wired.com/",
    "https://www.theatlantic.com/",
    "https://www.economist.com/",
    "https://www.bloomberg.com/",
    "https://apnews.com/",
    "https://www.npr.org/",
    "https://www.pbs.org/",
    "https://www.smithsonianmag.com/",
    "https://www.britannica.com/",
    "https://www.sciencedirect.com/",
    "https://www.springer.com/",
    "https://www.ieee.org/",
    "https://dev.to/",
    "https://news.ycombinator.com/",
    "https://www.quora.com/",
    "https://www.goodreads.com/",
    "https://www.imdb.com/",
    "https://www.amazon.com/",
    "https://www.ebay.com/",
    "https://www.walmart.com/",
    "https://www.target.com/",
    "https://www.etsy.com/",
    "https://www.alibaba.com/",
    "https://www.zillow.com/",
    "https://www.yelp.com/",
    "https://www.tripadvisor.com/",
    "https://www.booking.com/",
    "https://twitter.com/",
    "https://www.facebook.com/",
    "https://www.linkedin.com/",
    "https://www.instagram.com/",
    "https://www.youtube.com/",
    "https://www.tiktok.com/",
    "https://www.pinterest.com/",
    "https://www.tumblr.com/",
    "https://wordpress.org/",
    "https://www.blogger.com/",
]
