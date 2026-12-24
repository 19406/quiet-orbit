import logging

from app.config import SCRAPE_LIMIT, ensure_directories
from app.scraper import ZendeskScraper
from app.storage import ArticleStorage


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/scraper.log", encoding="utf-8"),
        ],
    )


def main():
    ensure_directories()
    setup_logging()

    logger = logging.getLogger(__name__)

    scraper = ZendeskScraper()

    try:
        logger.info("Starting Quiet Orbit scraper")

        articles = scraper.fetch_articles(limit=SCRAPE_LIMIT)

        logger.info("Collected %d articles", len(articles))

        if len(articles) < SCRAPE_LIMIT:
            raise RuntimeError(f"Expected at least {SCRAPE_LIMIT} articles, but collected only {len(articles)}")

        storage = ArticleStorage()

        saved_files = storage.save_articles(articles)

        logger.info("Successfully saved %d/%d articles", len(saved_files), len(articles))

        if len(saved_files) != len(articles):
            raise RuntimeError("Some articles failed to save")

        logger.info("Scraping completed successfully")

    finally:
        scraper.close()


if __name__ == "__main__":
    main()
