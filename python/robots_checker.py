import urllib.robotparser
import urllib.parse
import requests
import time


class RobotsChecker:

    AI_CRAWLERS = {
        "GPTBot": "GPTBot",
        "ChatGPT-User": "ChatGPT-User",
        "Google-Extended": "Google-Extended",
        "CCBot": "CCBot",
        "anthropic-ai": "anthropic-ai",
    }

    def __init__(self, user_agent="GPTBot", timeout=5):
        self.user_agent = user_agent
        self.timeout = timeout
        self.cache = {}

    def _get_domain(self, url):
        parsed = urllib.parse.urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def fetch_robots_txt(self, url):
        domain = self._get_domain(url)
        if domain in self.cache:
            return self.cache[domain]

        robots_url = f"{domain}/robots.txt"
        try:
            resp = requests.get(robots_url, timeout=self.timeout,
                                headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                raw_text = resp.text
            else:
                raw_text = ""
        except (requests.RequestException, Exception):
            raw_text = ""

        parser = urllib.robotparser.RobotFileParser()
        parser.parse(raw_text.splitlines())

        self.cache[domain] = (raw_text, parser)
        return raw_text, parser

    def is_allowed(self, url):
        _, parser = self.fetch_robots_txt(url)
        return parser.can_fetch(self.user_agent, url)

    def get_crawl_delay(self, url):
        _, parser = self.fetch_robots_txt(url)
        return parser.crawl_delay(self.user_agent)

    def analyze_all_crawlers(self, url):
        raw_text, _ = self.fetch_robots_txt(url)
        results = {}
        for name, ua in self.AI_CRAWLERS.items():
            parser = urllib.robotparser.RobotFileParser()
            parser.parse(raw_text.splitlines())
            results[name] = parser.can_fetch(ua, url)
        return results

    def get_blocking_summary(self, urls, delay_between=0.5):
        results = []
        for url in urls:
            domain = self._get_domain(url)
            if domain not in self.cache:
                time.sleep(delay_between)

            crawler_status = self.analyze_all_crawlers(url)
            crawl_delay = self.get_crawl_delay(url)

            results.append({
                "url": url,
                "domain": domain,
                "gptbot_allowed": crawler_status.get("GPTBot", True),
                "all_crawlers": crawler_status,
                "crawl_delay": crawl_delay,
                "blocks_any_ai": not all(crawler_status.values()),
                "blocks_all_ai": not any(crawler_status.values()),
            })

        return results
