import logging
import os
from pathlib import Path

from dotenv import set_key
from openai import OpenAI

from app.config import ARTICLES_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

ENV_FILE = PROJECT_ROOT / ".env"
VECTOR_STORE_NAME = "OptiSigns Support Knowledge Base"


class VectorStoreManager:
    """Create an OpenAI Vector Store and upload Markdown articles."""

    def __init__(self):
        self.client = OpenAI()
        self.vector_store_id = os.getenv("OPENAI_VECTOR_STORE_ID", "").strip()

    def get_or_create_vector_store(self) -> str:
        """Reuse the configured Vector Store or create a new one."""

        if self.vector_store_id:
            store = self.client.vector_stores.retrieve(vector_store_id=self.vector_store_id)
            logger.info("Using existing Vector Store: %s", store.id)
            return store.id

        store = self.client.vector_stores.create(name=VECTOR_STORE_NAME)

        self.vector_store_id = store.id

        # Persist the ID so future runs reuse the same Vector Store.
        set_key(str(ENV_FILE), "OPENAI_VECTOR_STORE_ID", store.id)
        os.environ["OPENAI_VECTOR_STORE_ID"] = store.id

        logger.info("Created Vector Store: %s", store.id)
        return store.id

    def upload_markdown_files(self) -> dict:
        """Upload all Markdown articles and wait for indexing."""

        if not ARTICLES_DIR.exists():
            raise FileNotFoundError(f"Articles directory does not exist: {ARTICLES_DIR}")

        markdown_files = sorted(ARTICLES_DIR.glob("*.md"))

        if not markdown_files:
            raise FileNotFoundError(f"No Markdown articles found in: {ARTICLES_DIR}")

        vector_store_id = self.get_or_create_vector_store()

        uploaded = 0

        for filepath in markdown_files:
            logger.info("Uploading: %s", filepath.name)

            with filepath.open("rb") as file:
                result = self.client.vector_stores.files.upload_and_poll(vector_store_id=vector_store_id, file=file)

            if result.status != "completed":
                raise RuntimeError(f"Indexing failed for {filepath.name}: {result.status}")

            uploaded += 1
            logger.info("Indexed successfully: %s", filepath.name)

        summary = {
            "vector_store_id": vector_store_id,
            "total_files": len(markdown_files),
            "uploaded_files": uploaded,
        }

        logger.info("Vector Store upload completed: %s", summary)
        return summary


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    manager = VectorStoreManager()
    summary = manager.upload_markdown_files()

    print("\nVector Store upload completed!")
    print(f"Vector Store ID: {summary['vector_store_id']}")
    print(f"Total Markdown files: {summary['total_files']}")
    print(f"Uploaded successfully: {summary['uploaded_files']}")


if __name__ == "__main__":
    main()
