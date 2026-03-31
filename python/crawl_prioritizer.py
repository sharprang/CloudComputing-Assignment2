import urllib.parse
import re
from collections import Counter


class CrawlPrioritizer:

    HIGH_QUALITY_PATTERNS = [
        r"/wiki/", r"/docs/", r"/documentation/", r"/guide/",
        r"/tutorial/", r"/blog/", r"/article/", r"/research/",
        r"/paper/", r"/publication/", r"/report/", r"/faq/",
        r"/reference/", r"/manual/", r"/handbook/",
    ]

    LOW_QUALITY_PATTERNS = [
        r"/login", r"/signin", r"/signup", r"/register",
        r"/cart", r"/checkout", r"/account", r"/admin",
        r"/ad/", r"/ads/", r"/tracking", r"/pixel",
        r"/search\?", r"/404", r"/error",
    ]

    def __init__(self, graph, pagerank_scores, weights=None):
        self.graph = graph
        self.scores = pagerank_scores
        self.weights = weights or {
            "authority": 0.40,
            "compliance": 0.25,
            "content": 0.15,
            "diversity": 0.10,
            "hub": 0.10,
        }

        if pagerank_scores:
            self._max_pr = max(pagerank_scores.values())
            self._min_pr = min(pagerank_scores.values())
        else:
            self._max_pr = 1.0
            self._min_pr = 0.0

    def authority_score(self, url):
        pr = self.scores.get(url, 0.0)
        if self._max_pr == self._min_pr:
            return 0.5
        return (pr - self._min_pr) / (self._max_pr - self._min_pr)

    def hub_score(self, url):
        outlinks = self.graph.get(url, [])
        if not outlinks:
            return 0.0
        outlink_scores = [self.scores.get(link, 0.0) for link in outlinks
                          if link in self.scores]
        if not outlink_scores:
            return 0.0
        avg = sum(outlink_scores) / len(outlink_scores)
        if self._max_pr == self._min_pr:
            return 0.5
        return (avg - self._min_pr) / (self._max_pr - self._min_pr)

    def content_signal_score(self, url):
        path = urllib.parse.urlparse(url).path.lower()

        for pattern in self.HIGH_QUALITY_PATTERNS:
            if re.search(pattern, path):
                return 1.0

        for pattern in self.LOW_QUALITY_PATTERNS:
            if re.search(pattern, path):
                return 0.0

        return 0.5

    def domain_diversity_score(self, url, domain_counts=None):
        if domain_counts is None:
            return 0.5  # Neutral if no context

        domain = urllib.parse.urlparse(url).netloc
        count = domain_counts.get(domain, 0)
        max_count = max(domain_counts.values()) if domain_counts else 1
        return 1.0 - (count / (max_count + 1))

    def compliance_score(self, url, checker):
        return 1.0 if checker.is_allowed(url) else 0.0

    def composite_score(self, url, checker=None, domain_counts=None):
        w = self.weights
        score = 0.0

        score += w["authority"] * self.authority_score(url)
        score += w["hub"] * self.hub_score(url)
        score += w["content"] * self.content_signal_score(url)
        score += w["diversity"] * self.domain_diversity_score(url, domain_counts)

        if checker is not None:
            compliance = self.compliance_score(url, checker)
            score += w["compliance"] * compliance
            if compliance == 0.0:
                score *= 0.1
        else:
            score += w["compliance"] * 0.5

        return score

    def get_top_k(self, k, checker=None, filter_blocked=True):
        domain_counts = Counter()
        for url in self.graph:
            domain = urllib.parse.urlparse(url).netloc
            domain_counts[domain] += 1

        results = []
        for url in self.graph:
            comp = self.composite_score(url, checker, domain_counts)
            breakdown = {
                "authority": self.authority_score(url),
                "hub": self.hub_score(url),
                "content": self.content_signal_score(url),
                "diversity": self.domain_diversity_score(url, domain_counts),
                "compliance": self.compliance_score(url, checker) if checker else None,
                "composite": comp,
                "pagerank_raw": self.scores.get(url, 0.0),
            }
            results.append((url, comp, breakdown))

        results.sort(key=lambda x: x[1], reverse=True)

        if filter_blocked and checker:
            results = [r for r in results if r[2]["compliance"] > 0]

        return results[:k]

    def get_top_k_by_method(self, k, checker=None):
        domain_counts = Counter()
        for url in self.graph:
            domain = urllib.parse.urlparse(url).netloc
            domain_counts[domain] += 1

        pure_pr = [(url, self.authority_score(url)) for url in self.graph]
        pure_pr.sort(key=lambda x: x[1], reverse=True)

        if checker:
            pr_filtered = [(url, self.authority_score(url))
                           for url in self.graph if checker.is_allowed(url)]
            pr_filtered.sort(key=lambda x: x[1], reverse=True)
        else:
            pr_filtered = pure_pr

        composite = self.get_top_k(k, checker, filter_blocked=False)
        composite_filtered = self.get_top_k(k, checker, filter_blocked=True)

        return {
            "pure_pagerank": [(u, s) for u, s in pure_pr[:k]],
            "pagerank_filtered": [(u, s) for u, s in pr_filtered[:k]],
            "composite": [(u, s, b) for u, s, b in composite],
            "composite_filtered": [(u, s, b) for u, s, b in composite_filtered],
        }
