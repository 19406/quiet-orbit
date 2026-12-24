import logging
import re
import time
from typing import Any
from urllib.parse import urlparse

import requests

from app.config import ZENDESK_BASE_URL, ZENDESK_LOCALE, ZENDESK_PAGE_SIZE, REQUEST_TIMEOUT, REQUEST_DELAY

logger = logging.getLogger(__name__)


class ZendeskScraper:
    """Scrape published articles from OptiSigns Help Center."""

    def __init__(self):
        self.session = requests.Session()

        self.session.headers.update({
            "User-Agent": "QuietOrbitKnowledgeBot/1.0",
            "Accept": "application/json",
        })

        self.base_host = urlparse(ZENDESK_BASE_URL).netloc

    def _get(self, url: str) -> dict[str, Any]:
        """Request a Zendesk API endpoint."""

        parsed = urlparse(url)

        if parsed.scheme != "https" or parsed.netloc != self.base_host:
            raise ValueError(f"Unexpected API URL: {url}")

        response = self.session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def slugify(title: str) -> str:
        """Convert an article title into a filesystem-safe slug."""

        slug = title.lower().strip()
        slug = re.sub(r"[^\w\s-]", "", slug)
        slug = re.sub(r"[\s_-]+", "-", slug)
        slug = slug.strip("-")

        return slug or "untitled"

    def fetch_articles(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch published articles with pagination."""

        url = (
            f"{ZENDESK_BASE_URL}/api/v2/help_center/"
            f"{ZENDESK_LOCALE}/articles.json"
            f"?per_page={ZENDESK_PAGE_SIZE}"
        )

        articles = []
        seen_ids = set()

        while url:
            logger.info("Fetching articles: %s", url)

            data = self._get(url)

            for article in data.get("articles", []):
                if article.get("draft", False): continue

                if not article.get("body"): continue

                article_id = article.get("id")

                if article_id in seen_ids: continue

                seen_ids.add(article_id)
                articles.append(article)

                logger.info("Found article %s: %s", article_id, article.get("title"))

                if limit and len(articles) >= limit:
                    return articles

            url = data.get("next_page")

            if url:
                time.sleep(REQUEST_DELAY)

        logger.info("Total articles collected: %s", len(articles))

        return articles

    def close(self):
        self.session.close()
