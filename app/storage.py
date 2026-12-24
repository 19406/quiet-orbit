import json
import logging
from pathlib import Path

from app.config import ARTICLES_DIR
from app.scraper import ZendeskScraper
from app.markdown_converter import MarkdownConverter

logger = logging.getLogger(__name__)


class ArticleStorage:
    """Save scraped articles as Markdown files."""

    def __init__(self, output_dir: Path = ARTICLES_DIR):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_article(self, article: dict) -> Path:
        article_id = article.get("id")
        title = article.get("title", "untitled")

        slug = ZendeskScraper.slugify(title)

        filename = f"{slug}-{article_id}.md"
        filepath = self.output_dir / filename

        content = MarkdownConverter.convert_article(article)

        # Atomic write to avoid partially written files.
        temp_path = filepath.with_suffix(".md.tmp")
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(filepath)

        logger.info("Saved: %s", filepath.name)

        return filepath

    def save_articles(self, articles: list[dict]) -> list[Path]:
        saved_files = []

        for article in articles:
            try:
                filepath = self.save_article(article)
                saved_files.append(filepath)
            except Exception:
                logger.exception("Failed to save article ID: %s", article.get("id"))

        return saved_files
