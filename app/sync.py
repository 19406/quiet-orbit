import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv
from openai import OpenAI

from app.config import GEMINI_MANIFEST_FILE, OPENAI_MANIFEST_FILE, PROJECT_ROOT
from app.scraper import ZendeskScraper
from app.storage import ArticleStorage

load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)


class IndexingFailed(RuntimeError):
    """Raised when a provider reports a permanent indexing failure."""

    def __init__(self, message, identifier=None):
        super().__init__(message)
        self.identifier = identifier


class _ConcurrentArticleSync:
    """Shared concurrent synchronization workflow."""

    MANIFEST_VERSION = 1
    PROVIDER = ""
    DOCUMENT_KEY = ""

    def __init__(self, scraper=None, storage=None, manifest_file=None):
        self.scraper = scraper or ZendeskScraper()
        self.storage = storage or ArticleStorage()
        self.manifest_file = Path(manifest_file)

        self.max_workers = max(1, int(os.getenv("SYNC_MAX_WORKERS", "3")))
        self.poll_interval = max(1, int(os.getenv("SYNC_POLL_INTERVAL", "2")))
        self.max_wait_seconds = max(30, int(os.getenv("SYNC_MAX_WAIT_SECONDS", "1800")))

        self._manifest_lock = RLock()
        self._stats_lock = RLock()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _hash_file(filepath):
        digest = hashlib.sha256()

        with filepath.open("rb") as file:
            for chunk in iter(lambda: file.read(8192), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def _load_manifest(self):
        raise NotImplementedError

    def _save_manifest(self, manifest):
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)

        temp_file = self.manifest_file.with_suffix(".json.tmp")

        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)

        temp_file.replace(self.manifest_file)

    def _upload(self, filepath):
        raise NotImplementedError

    def _wait_for_indexing(self, identifier):
        raise NotImplementedError

    def _delete_old_document(self, document_name):
        raise NotImplementedError

    def _cleanup_failed_upload(self, identifier):
        """Best-effort cleanup after a permanent indexing failure."""

        if not identifier:
            return

        try:
            self._delete_old_document(identifier)
        except Exception:
            logger.warning("Could not clean up failed %s upload: %s", self.PROVIDER, identifier, exc_info=True)

    def _build_record(self, article, filepath, content_hash, document_name):
        return {
            "title": article["title"],
            "url": article["html_url"],
            "updated_at": article.get("updated_at"),
            "content_sha256": content_hash,
            "markdown_file": filepath.name,
            self.DOCUMENT_KEY: document_name,
            "status": "completed",
            "synced_at": self._now(),
        }

    def _save_pending(self, manifest, article_id, identifier, current):
        article = current["article"]

        pending_record = {
            "identifier": identifier,
            "content_sha256": current["content_hash"],
            "markdown_file": current["filepath"].name,
            "article": {
                "title": article["title"],
                "html_url": article["html_url"],
                "updated_at": article.get("updated_at"),
            },
            "started_at": self._now(),
        }

        with self._manifest_lock:
            manifest.setdefault("pending", {})[article_id] = (pending_record)
            self._save_manifest(manifest)

    def _remove_pending(self, manifest, article_id):
        with self._manifest_lock:
            manifest.setdefault("pending", {}).pop(article_id, None)
            self._save_manifest(manifest)

    def _complete_pending(self, article_id, pending, old_record, current, manifest):
        """
        Resume an earlier operation.

        The completed record must use the original pending hash,
        not the hash of the latest local Markdown file.
        """

        identifier = pending["identifier"]

        document_name = self._wait_for_indexing(identifier)

        article = pending.get("article") or current["article"]
        filepath = current["filepath"]

        record = self._build_record(article, filepath, pending["content_sha256"], document_name)

        # Keep the filename associated with the original upload.
        record["markdown_file"] = pending.get("markdown_file", filepath.name)

        # Persist the completed document before deleting the old one.
        with self._manifest_lock:
            manifest["articles"][article_id] = record
            manifest.setdefault("pending", {}).pop(article_id, None)
            self._save_manifest(manifest)

        old_document = (old_record.get(self.DOCUMENT_KEY) if old_record else None)

        if old_document and old_document != document_name:
            try:
                self._delete_old_document(old_document)
            except Exception:
                logger.exception("Could not remove replaced %s document: %s", self.PROVIDER, old_document)

        return record

    def _process_article(self, article_id, current, manifest, stats, errors):
        article = current["article"]
        filepath = current["filepath"]
        content_hash = current["content_hash"]

        with self._manifest_lock:
            old_record = manifest["articles"].get(article_id)
            pending = manifest.setdefault("pending", {}).get(article_id)

        if (
            not pending
            and old_record
            and old_record.get("content_sha256") == content_hash
            and old_record.get(self.DOCUMENT_KEY)
            and old_record.get("status") == "completed"
        ):
            with self._stats_lock:
                stats["unchanged"] += 1

            logger.info("Unchanged %s article: %s - %s", self.PROVIDER, article_id, article["title"])
            return

        # Preserve the original classification even if a pending
        # operation is completed before uploading the latest version.
        was_update = old_record is not None

        try:
            if pending:
                logger.info("Resuming %s operation for article %s", self.PROVIDER, article_id)

                try:
                    completed_record = self._complete_pending(article_id, pending, old_record, current, manifest)

                except IndexingFailed as exc:
                    logger.error("%s indexing failed permanently for article %s: %s", self.PROVIDER, article_id, exc)

                    self._remove_pending(manifest, article_id)

                    self._cleanup_failed_upload(exc.identifier or pending["identifier"])

                    pending = None

                else:
                    old_record = completed_record
                    pending = None

                    # The pending upload already contains the latest
                    # content. No additional upload is necessary.
                    if (completed_record["content_sha256"] == content_hash):
                        with self._stats_lock:
                            stats["updated" if was_update else "new"] += 1

                        return

                    # The article changed while the previous operation
                    # was running. Upload the latest version below.

            is_update = was_update

            logger.info(
                "%s %s article: %s - %s",
                "Updating" if is_update else "Adding",
                self.PROVIDER,
                article_id,
                article["title"],
            )

            # Upload the current Markdown file.
            identifier = self._upload(filepath)

            # Persist the identifier before polling.
            self._save_pending(manifest, article_id, identifier, current)

            try:
                document_name = self._wait_for_indexing(identifier)

            except IndexingFailed as exc:
                self._remove_pending(manifest, article_id)

                self._cleanup_failed_upload(exc.identifier or identifier)

                raise

            new_record = self._build_record(article, filepath, content_hash, document_name)

            # Save the new document before removing the previous one.
            with self._manifest_lock:
                manifest["articles"][article_id] = new_record
                manifest.setdefault("pending", {}).pop(article_id, None)
                self._save_manifest(manifest)

            old_document = (old_record.get(self.DOCUMENT_KEY) if old_record else None)

            if old_document and old_document != document_name:
                try:
                    self._delete_old_document(old_document)
                except Exception:
                    logger.exception("Could not remove old %s document for article %s", self.PROVIDER, article_id)

            with self._stats_lock:
                stats["updated" if is_update else "new"] += 1

            logger.info("Completed %s article: %s - %s", self.PROVIDER, article_id, article["title"])

        except Exception as exc:
            with self._stats_lock:
                stats["failed"] += 1
                errors.append({
                    "article_id": article_id,
                    "title": article["title"],
                    "error": str(exc),
                })

            logger.exception("%s synchronization failed for article %s", self.PROVIDER, article_id)

    def sync(self):
        logger.info("Starting %s article synchronization", self.PROVIDER)
        logger.info("Manifest: %s", self.manifest_file)
        logger.info("Concurrency: %s", self.max_workers)

        articles = self.scraper.fetch_articles(limit=None)

        if not articles:
            raise RuntimeError("Scraper returned no articles. Synchronization was stopped to protect existing data.")

        current_articles = {}

        for article in articles:
            article_id = str(article["id"])
            filepath = self.storage.save_article(article)

            current_articles[article_id] = {
                "article": article,
                "filepath": filepath,
                "content_hash": self._hash_file(filepath),
            }

        manifest = self._load_manifest()

        stats = {
            "total_articles": len(current_articles),
            "new": 0,
            "updated": 0,
            "unchanged": 0,
            "failed": 0,
        }

        errors = []

        with ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix=f"{self.PROVIDER.lower()}-sync",
        ) as executor:
            futures = [
                executor.submit(
                    self._process_article,
                    article_id,
                    current,
                    manifest,
                    stats,
                    errors,
                )
                for article_id, current in current_articles.items()
            ]

            for future in as_completed(futures):
                # Individual article failures are handled in the worker.
                future.result()

        logger.info("%s synchronization completed: %s", self.PROVIDER, stats)

        return {
            **stats,
            "errors": errors,
            "manifest_file": str(self.manifest_file),
        }


class ArticleSync(_ConcurrentArticleSync):
    """Synchronize Zendesk Markdown articles with OpenAI Vector Store."""

    PROVIDER = "OpenAI"
    DOCUMENT_KEY = "openai_file_id"

    def __init__(self, scraper=None, storage=None, client=None, manifest_file=None):
        super().__init__(
            scraper=scraper,
            storage=storage,
            manifest_file=manifest_file or OPENAI_MANIFEST_FILE,
        )

        self.client = client or OpenAI()

        self.vector_store_id = os.getenv("OPENAI_VECTOR_STORE_ID", "").strip()

        if not self.vector_store_id:
            raise ValueError("OPENAI_VECTOR_STORE_ID is missing from .env")

    def _load_manifest(self):
        if not self.manifest_file.exists():
            return {
                "version": self.MANIFEST_VERSION,
                "vector_store_id": self.vector_store_id,
                "articles": {},
                "pending": {},
            }

        with self.manifest_file.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        saved_store_id = manifest.get("vector_store_id")

        if (saved_store_id and saved_store_id != self.vector_store_id):
            raise ValueError("Manifest Vector Store ID does not match .env")

        manifest.setdefault("articles", {})
        manifest.setdefault("pending", {})
        manifest["vector_store_id"] = self.vector_store_id

        return manifest

    def _upload(self, filepath):
        with filepath.open("rb") as file:
            result = self.client.vector_stores.files.upload(vector_store_id=self.vector_store_id, file=file)

        if not getattr(result, "id", None):
            raise RuntimeError(f"OpenAI upload returned no file ID for {filepath.name}")

        return result.id

    def _wait_for_indexing(self, file_id):
        result = self.client.vector_stores.files.poll(
            file_id=file_id,
            vector_store_id=self.vector_store_id,
            poll_interval_ms=self.poll_interval * 1000,
            max_wait_seconds=self.max_wait_seconds,
        )

        if result.status != "completed":
            if result.status in { "failed", "cancelled", "expired" }:
                raise IndexingFailed(f"OpenAI indexing failed for {file_id}: {result.status}", identifier=file_id)

            raise TimeoutError(f"OpenAI indexing is still pending for file {file_id}")

        return result.id

    def _delete_old_document(self, file_id):
        result = self.client.vector_stores.files.delete(vector_store_id=self.vector_store_id, file_id=file_id)

        if not result.deleted:
            raise RuntimeError(f"Could not remove old OpenAI Vector Store file: {file_id}")

        logger.info("Removed old OpenAI file: %s", file_id)


class GeminiArticleSync(_ConcurrentArticleSync):
    """Synchronize Zendesk Markdown articles with Gemini File Search."""

    PROVIDER = "Gemini"
    DOCUMENT_KEY = "gemini_document_name"

    def __init__(self, scraper=None, storage=None, client=None, file_search_store=None, manifest_file=None):
        from google import genai

        super().__init__(
            scraper=scraper,
            storage=storage,
            manifest_file=manifest_file or GEMINI_MANIFEST_FILE,
        )

        self.client = client or genai.Client()

        self.file_search_store = (file_search_store or os.getenv("GEMINI_FILE_SEARCH_STORE", "").strip())

        if not self.file_search_store:
            raise ValueError("GEMINI_FILE_SEARCH_STORE is missing from .env")

    def _load_manifest(self):
        if not self.manifest_file.exists():
            return {
                "version": self.MANIFEST_VERSION,
                "file_search_store": self.file_search_store,
                "articles": {},
                "pending": {},
            }

        with self.manifest_file.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        saved_store = manifest.get("file_search_store")

        if (saved_store and saved_store != self.file_search_store):
            raise ValueError("Manifest File Search Store does not match .env")

        manifest.setdefault("articles", {})
        manifest.setdefault("pending", {})
        manifest["file_search_store"] = self.file_search_store

        return manifest

    def _upload(self, filepath):
        operation = (
            self.client.file_search_stores.upload_to_file_search_store(
                file=str(filepath),
                file_search_store_name=self.file_search_store,
                config={
                    "display_name": filepath.name,
                },
            )
        )

        if not getattr(operation, "name", None):
            raise RuntimeError(f"Gemini upload returned no operation name for {filepath.name}")

        return operation.name

    def _wait_for_indexing(self, operation_name):
        from google.genai import types

        operation = types.UploadToFileSearchStoreOperation(name=operation_name)

        deadline = time.monotonic() + self.max_wait_seconds

        while not operation.done:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Gemini indexing is still pending: {operation_name}")

            time.sleep(self.poll_interval)

            operation = self.client.operations.get(operation)

        if operation.error:
            raise IndexingFailed(f"Gemini indexing failed for {operation_name}: {operation.error}", identifier=operation_name)

        response = operation.response

        document_name = (
            getattr(response, "document_name", None)
            or getattr(response, "documentName", None)
        )

        if not document_name:
            raise RuntimeError(f"Gemini indexing completed but no document name was returned for {operation_name}")

        return document_name

    def _delete_old_document(self, document_name):
        self.client.file_search_stores.documents.delete(name=document_name)

        logger.info("Removed old Gemini document: %s", document_name)

    def _cleanup_failed_upload(self, identifier):
        # Gemini operation names are not document names.
        # Do not attempt to delete a document using an operation name.
        logger.info("Gemini failed operation retained for provider-side cleanup: %s", identifier)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    provider = os.getenv("AI_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        syncer = ArticleSync()

    elif provider == "gemini":
        syncer = GeminiArticleSync()

    else:
        raise ValueError(f"Unsupported AI_PROVIDER: {provider}. Choose openai or gemini.")

    summary = syncer.sync()

    print("\nArticle synchronization completed!")
    print(f"Provider: {provider}")
    print(f"Total articles: {summary['total_articles']}")
    print(f"New articles: {summary['new']}")
    print(f"Updated articles: {summary['updated']}")
    print(f"Unchanged articles: {summary['unchanged']}")
    print(f"Failed articles: {summary['failed']}")

    if summary["failed"]:
        print("\nSome articles failed. Check the logs and run synchronization again.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()