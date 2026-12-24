
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.sync import ArticleSync, GeminiArticleSync


# ============================================================
# Shared test fixtures
# ============================================================

class FakeScraper:
    def __init__(self, articles):
        self.articles = articles

    def fetch_articles(self, limit=None):
        return self.articles


class FakeStorage:
    def __init__(self, directory, contents=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.contents = contents or {}

    def save_article(self, article):
        filepath = self.directory / f"article-{article['id']}.md"

        content = self.contents.get(
            str(article["id"]),
            f"# {article['title']}\n\nOriginal content.",
        )

        filepath.write_text(content, encoding="utf-8")

        return filepath


def make_article(article_id="101", title="Test Article", content=None):
    return {
        "id": article_id,
        "title": title,
        "html_url": (
            f"https://support.optisigns.com/hc/articles/{article_id}"
        ),
        "updated_at": "2026-12-22T10:00:00Z",
        "body": content or "Original content.",
    }


def read_manifest(filepath):
    return json.loads(filepath.read_text(encoding="utf-8"))


# ============================================================
# OpenAI fake client
# ============================================================

class FakeVectorStoreFiles:
    def __init__(self):
        self.remote_files = []
        self.uploaded_files = []
        self.deleted_files = []

        self.upload_status = "completed"
        self.poll_status = "completed"
        self.poll_error = None

        self.next_file_id = 1
        self.poll_calls = []

    def list(self, vector_store_id, limit=100, after=None):
        return SimpleNamespace(
            data=self.remote_files,
            has_more=False,
            last_id=(
                self.remote_files[-1].id
                if self.remote_files
                else None
            ),
        )

    def upload(self, vector_store_id, file):
        filename = Path(file.name).name
        self.uploaded_files.append(filename)

        file_id = f"file_new_{self.next_file_id}"
        self.next_file_id += 1

        return SimpleNamespace(id=file_id)

    def poll(
        self,
        file_id,
        vector_store_id,
        poll_interval_ms=1000,
        max_wait_seconds=1800,
    ):
        self.poll_calls.append(file_id)

        if self.poll_error:
            raise self.poll_error

        return SimpleNamespace(
            id=file_id,
            status=self.poll_status,
        )

    def delete(self, vector_store_id, file_id):
        self.deleted_files.append(file_id)

        return SimpleNamespace(deleted=True)


class FakeOpenAI:
    def __init__(self):
        self.vector_store_files = FakeVectorStoreFiles()

        self.vector_stores = SimpleNamespace(
            files=self.vector_store_files
        )


# ============================================================
# Gemini fake client
# ============================================================

class FakeGeminiOperation:
    def __init__(
        self,
        name="operations/test-operation",
        document_name=None,
        done=True,
        error=None,
    ):
        self.name = name
        self.done = done
        self.error = error

        self.response = (
            SimpleNamespace(document_name=document_name)
            if document_name
            else None
        )


class FakeGeminiUpload:
    def __init__(self):
        self.uploaded_files = []
        self.fail_upload = False
        self.next_document_id = 1
        self.operations = {}

    def upload_to_file_search_store(
        self,
        file_search_store_name,
        file,
        config=None,
    ):
        filename = Path(file).name
        self.uploaded_files.append(filename)

        operation_name = (
            f"operations/gemini-upload-{self.next_document_id}"
        )

        if self.fail_upload:
            operation = FakeGeminiOperation(
                name=operation_name,
                done=True,
                error=SimpleNamespace(message="Indexing failed"),
            )
        else:
            document_name = (
                f"{file_search_store_name}/documents/"
                f"document-{self.next_document_id}"
            )

            operation = FakeGeminiOperation(
                name=operation_name,
                document_name=document_name,
                done=True,
            )

        self.operations[operation_name] = operation
        self.next_document_id += 1

        return operation


class FakeGeminiOperations:
    def __init__(self, upload):
        self.upload = upload
        self.get_calls = []

    def get(self, operation):
        self.get_calls.append(operation.name)

        return self.upload.operations[operation.name]


class FakeGeminiDocuments:
    def __init__(self):
        self.deleted_documents = []

    def delete(self, name, config=None):
        self.deleted_documents.append(name)


class FakeGeminiFileSearchStores:
    def __init__(self):
        self.upload = FakeGeminiUpload()
        self.documents = FakeGeminiDocuments()

    def upload_to_file_search_store(
        self,
        file_search_store_name,
        file,
        config=None,
    ):
        return self.upload.upload_to_file_search_store(
            file_search_store_name=file_search_store_name,
            file=file,
            config=config,
        )


class FakeGemini:
    def __init__(self):
        self.file_search_stores = FakeGeminiFileSearchStores()

        self.operations = FakeGeminiOperations(
            self.file_search_stores.upload
        )


# ============================================================
# Sync factory helpers
# ============================================================

def create_sync(
    tmp_path,
    articles,
    client=None,
    contents=None,
):
    client = client or FakeOpenAI()

    storage = FakeStorage(
        tmp_path / "articles",
        contents=contents,
    )

    syncer = ArticleSync(
        scraper=FakeScraper(articles),
        storage=storage,
        client=client,
        manifest_file=tmp_path / "manifest.json",
    )

    return syncer, client


def create_gemini_sync(
    tmp_path,
    articles,
    client=None,
    contents=None,
):
    client = client or FakeGemini()

    storage = FakeStorage(
        tmp_path / "articles",
        contents=contents,
    )

    syncer = GeminiArticleSync(
        scraper=FakeScraper(articles),
        storage=storage,
        client=client,
        file_search_store="fileSearchStores/test-store",
        manifest_file=tmp_path / "gemini.json",
    )

    return syncer, client


def save_manifest(syncer, articles):
    records = {}

    for article in articles:
        filepath = (
            syncer.storage.directory
            / f"article-{article['id']}.md"
        )

        filepath.write_text(
            f"# {article['title']}\n\nOriginal content.",
            encoding="utf-8",
        )

        records[str(article["id"])] = syncer._build_record(
            article,
            filepath,
            syncer._hash_file(filepath),
            f"file_old_{article['id']}",
        )

    manifest = {
        "version": 1,
        "vector_store_id": getattr(
            syncer,
            "vector_store_id",
            None,
        ),
        "file_search_store": getattr(
            syncer,
            "file_search_store",
            None,
        ),
        "articles": records,
        "pending": {},
    }

    syncer._save_manifest(manifest)


def create_pending(
    syncer,
    article,
    identifier,
    content,
):
    filepath = (
        syncer.storage.directory
        / f"article-{article['id']}.md"
    )

    filepath.write_text(content, encoding="utf-8")

    current = {
        "article": article,
        "filepath": filepath,
        "content_hash": syncer._hash_file(filepath),
    }

    manifest = syncer._load_manifest()

    syncer._save_pending(
        manifest,
        str(article["id"]),
        identifier,
        current,
    )

    return current


# ============================================================
# OpenAI ArticleSync tests
# ============================================================

def test_new_article_is_uploaded(tmp_path):
    article = make_article()

    syncer, client = create_sync(tmp_path, [article])

    result = syncer.sync()

    assert result["new"] == 1
    assert result["updated"] == 0
    assert result["unchanged"] == 0
    assert result["failed"] == 0

    assert client.vector_store_files.uploaded_files == [
        "article-101.md"
    ]

    assert client.vector_store_files.poll_calls == [
        "file_new_1"
    ]

    manifest = read_manifest(tmp_path / "manifest.json")

    assert "101" in manifest["articles"]
    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_new_1"
    )
    assert manifest["articles"]["101"]["status"] == "completed"
    assert manifest["pending"] == {}


def test_unchanged_article_is_not_uploaded_again(tmp_path):
    article = make_article()

    syncer, client = create_sync(tmp_path, [article])

    save_manifest(syncer, [article])

    result = syncer.sync()

    assert result["new"] == 0
    assert result["updated"] == 0
    assert result["unchanged"] == 1
    assert result["failed"] == 0

    assert client.vector_store_files.uploaded_files == []
    assert client.vector_store_files.deleted_files == []


def test_updated_article_replaces_old_file(tmp_path):
    article = make_article()

    syncer, client = create_sync(
        tmp_path,
        [article],
        contents={
            "101": "# Test Article\n\nUpdated content."
        },
    )

    save_manifest(syncer, [article])

    result = syncer.sync()

    assert result["updated"] == 1
    assert result["new"] == 0
    assert result["unchanged"] == 0
    assert result["failed"] == 0

    assert client.vector_store_files.uploaded_files == [
        "article-101.md"
    ]

    assert client.vector_store_files.deleted_files == [
        "file_old_101"
    ]

    manifest = read_manifest(tmp_path / "manifest.json")

    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_new_1"
    )


def test_second_sync_does_not_upload_existing_articles_again(
    tmp_path,
):
    articles = [
        make_article("101", "Article One"),
        make_article("102", "Article Two"),
    ]

    syncer, client = create_sync(tmp_path, articles)

    first_result = syncer.sync()

    assert first_result["new"] == 2
    assert first_result["failed"] == 0
    assert len(client.vector_store_files.uploaded_files) == 2

    second_result = syncer.sync()

    assert second_result["unchanged"] == 2
    assert second_result["new"] == 0
    assert second_result["updated"] == 0

    assert len(client.vector_store_files.uploaded_files) == 2
    assert client.vector_store_files.deleted_files == []


def test_old_file_is_not_deleted_when_indexing_fails(tmp_path):
    article = make_article()

    client = FakeOpenAI()
    client.vector_store_files.poll_status = "failed"

    syncer, client = create_sync(
        tmp_path,
        [article],
        client=client,
        contents={
            "101": "# Test Article\n\nUpdated content."
        },
    )

    save_manifest(syncer, [article])

    result = syncer.sync()

    assert result["failed"] == 1
    assert result["updated"] == 0
    assert result["errors"]

    # Failed newly uploaded file may be cleaned up.
    # The previous working file must remain untouched.
    assert "file_old_101" not in (
        client.vector_store_files.deleted_files
    )

    manifest = read_manifest(tmp_path / "manifest.json")

    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_old_101"
    )

    assert manifest["pending"] == {}


def test_timeout_preserves_pending_operation(tmp_path):
    article = make_article()

    client = FakeOpenAI()
    client.vector_store_files.poll_error = TimeoutError(
        "Indexing timeout"
    )

    syncer, client = create_sync(
        tmp_path,
        [article],
        client=client,
    )

    first_result = syncer.sync()

    assert first_result["failed"] == 1

    manifest = read_manifest(tmp_path / "manifest.json")

    assert "101" in manifest["pending"]
    assert manifest["pending"]["101"]["identifier"] == (
        "file_new_1"
    )

    # The next run can resume the existing upload.
    client.vector_store_files.poll_error = None

    second_result = syncer.sync()

    assert second_result["new"] == 1
    assert second_result["failed"] == 0

    assert client.vector_store_files.uploaded_files == [
        "article-101.md"
    ]

    manifest = read_manifest(tmp_path / "manifest.json")

    assert manifest["pending"] == {}
    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_new_1"
    )


def test_pending_operation_is_resumed_without_reupload(tmp_path):
    article = make_article()

    syncer, client = create_sync(tmp_path, [article])

    create_pending(
        syncer,
        article,
        "file_pending_101",
        "# Test Article\n\nOriginal content.",
    )

    result = syncer.sync()

    assert result["new"] == 1
    assert result["failed"] == 0

    assert client.vector_store_files.uploaded_files == []
    assert client.vector_store_files.poll_calls == [
        "file_pending_101"
    ]

    manifest = read_manifest(tmp_path / "manifest.json")

    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_pending_101"
    )
    assert manifest["pending"] == {}


def test_pending_operation_uses_original_hash_when_resumed(
    tmp_path,
):
    article = make_article()

    syncer, client = create_sync(tmp_path, [article])

    original_content = (
        "# Test Article\n\nOriginal content."
    )

    create_pending(
        syncer,
        article,
        "file_pending_101",
        original_content,
    )

    original_hash = syncer._hash_file(
        syncer.storage.directory / "article-101.md"
    )

    # Change local content after the previous upload started.
    syncer.storage.contents["101"] = (
        "# Test Article\n\nUpdated content."
    )

    result = syncer.sync()

    assert result["new"] == 1
    assert result["failed"] == 0

    # The old pending document is completed first,
    # then the latest content is uploaded.
    assert client.vector_store_files.uploaded_files == [
        "article-101.md"
    ]

    manifest = read_manifest(tmp_path / "manifest.json")

    assert manifest["articles"]["101"]["content_sha256"] != (
        original_hash
    )

    assert manifest["articles"]["101"]["openai_file_id"] == (
        "file_new_1"
    )

    assert "101" not in manifest["pending"]

    assert "file_pending_101" in (
        client.vector_store_files.deleted_files
    )


def test_concurrent_articles_are_all_saved_to_manifest(tmp_path):
    articles = [
        make_article("101", "Article One"),
        make_article("102", "Article Two"),
        make_article("103", "Article Three"),
        make_article("104", "Article Four"),
    ]

    syncer, client = create_sync(tmp_path, articles)

    result = syncer.sync()

    assert result["new"] == 4
    assert result["failed"] == 0

    manifest = read_manifest(tmp_path / "manifest.json")

    assert set(manifest["articles"].keys()) == {
        "101",
        "102",
        "103",
        "104",
    }

    assert len(client.vector_store_files.uploaded_files) == 4
    assert manifest["pending"] == {}


def test_empty_scraper_result_does_not_modify_manifest(tmp_path):
    syncer, client = create_sync(tmp_path, [])

    with pytest.raises(RuntimeError, match="no articles"):
        syncer.sync()

    assert not (tmp_path / "manifest.json").exists()
    assert client.vector_store_files.uploaded_files == []


def test_manifest_rejects_different_vector_store_id(tmp_path):
    article = make_article()

    syncer, _ = create_sync(tmp_path, [article])

    manifest = {
        "version": 1,
        "vector_store_id": "vs_another_store",
        "articles": {},
        "pending": {},
    }

    syncer.manifest_file.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        syncer.sync()


# ============================================================
# GeminiArticleSync tests
# ============================================================

def test_gemini_new_article_is_uploaded(tmp_path):
    article = make_article()

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
    )

    result = syncer.sync()

    assert result["new"] == 1
    assert result["updated"] == 0
    assert result["unchanged"] == 0
    assert result["failed"] == 0

    upload = client.file_search_stores.upload

    assert upload.uploaded_files == ["article-101.md"]

    manifest = read_manifest(tmp_path / "gemini.json")

    record = manifest["articles"]["101"]

    assert record["gemini_document_name"].endswith(
        "/documents/document-1"
    )

    assert record["status"] == "completed"
    assert manifest["pending"] == {}


def test_gemini_unchanged_article_is_not_uploaded_again(
    tmp_path,
):
    article = make_article()

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
    )

    first_result = syncer.sync()
    second_result = syncer.sync()

    assert first_result["new"] == 1
    assert second_result["unchanged"] == 1
    assert second_result["new"] == 0
    assert second_result["updated"] == 0

    assert (
        len(client.file_search_stores.upload.uploaded_files)
        == 1
    )


def test_gemini_updated_article_replaces_old_document(tmp_path):
    article = make_article()

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
        contents={
            "101": "# Test Article\n\nUpdated content."
        },
    )

    filepath = (
        syncer.storage.directory / "article-101.md"
    )

    filepath.write_text(
        "# Test Article\n\nOriginal content.",
        encoding="utf-8",
    )

    old_document = (
        "fileSearchStores/test-store/documents/old-document"
    )

    old_record = syncer._build_record(
        article,
        filepath,
        syncer._hash_file(filepath),
        old_document,
    )

    syncer._save_manifest({
        "version": 1,
        "file_search_store": syncer.file_search_store,
        "articles": {
            "101": old_record,
        },
        "pending": {},
    })

    result = syncer.sync()

    assert result["updated"] == 1
    assert result["new"] == 0
    assert result["unchanged"] == 0
    assert result["failed"] == 0

    assert (
        client.file_search_stores.documents.deleted_documents
        == [old_document]
    )

    manifest = read_manifest(tmp_path / "gemini.json")

    assert manifest["articles"]["101"][
        "gemini_document_name"
    ].endswith("/documents/document-1")


def test_gemini_failed_upload_does_not_delete_old_document(
    tmp_path,
):
    article = make_article()

    client = FakeGemini()
    client.file_search_stores.upload.fail_upload = True

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
        client=client,
        contents={
            "101": "# Test Article\n\nUpdated content."
        },
    )

    filepath = (
        syncer.storage.directory / "article-101.md"
    )

    filepath.write_text(
        "# Test Article\n\nOriginal content.",
        encoding="utf-8",
    )

    old_document = (
        "fileSearchStores/test-store/documents/old-document"
    )

    old_record = syncer._build_record(
        article,
        filepath,
        syncer._hash_file(filepath),
        old_document,
    )

    syncer._save_manifest({
        "version": 1,
        "file_search_store": syncer.file_search_store,
        "articles": {
            "101": old_record,
        },
        "pending": {},
    })

    result = syncer.sync()

    assert result["failed"] == 1
    assert result["updated"] == 0

    assert (
        client.file_search_stores.documents.deleted_documents
        == []
    )

    manifest = read_manifest(tmp_path / "gemini.json")

    assert manifest["articles"]["101"][
        "gemini_document_name"
    ] == old_document

    assert manifest["pending"] == {}


def test_gemini_pending_operation_is_resumed_without_reupload(
    tmp_path,
):
    article = make_article()

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
    )

    operation_name = "operations/pending-gemini-101"

    document_name = (
        "fileSearchStores/test-store/documents/pending-document"
    )

    create_pending(
        syncer,
        article,
        operation_name,
        "# Test Article\n\nOriginal content.",
    )

    client.file_search_stores.upload.operations[
        operation_name
    ] = FakeGeminiOperation(
        name=operation_name,
        document_name=document_name,
        done=True,
    )

    result = syncer.sync()

    assert result["new"] == 1
    assert result["failed"] == 0

    assert (
        client.file_search_stores.upload.uploaded_files
        == []
    )

    manifest = read_manifest(tmp_path / "gemini.json")

    assert manifest["articles"]["101"][
        "gemini_document_name"
    ] == document_name

    assert manifest["pending"] == {}


def test_gemini_timeout_preserves_pending_operation(tmp_path):
    article = make_article()

    syncer, client = create_gemini_sync(
        tmp_path,
        [article],
    )

    operation_name = "operations/pending-gemini-timeout"

    create_pending(
        syncer,
        article,
        operation_name,
        "# Test Article\n\nOriginal content.",
    )

    client.file_search_stores.upload.operations[
        operation_name
    ] = FakeGeminiOperation(
        name=operation_name,
        done=False,
    )

    # Avoid waiting for the normal timeout duration.
    syncer.max_wait_seconds = 30

    import app.sync as sync_module

    original_monotonic = sync_module.time.monotonic
    original_sleep = sync_module.time.sleep

    ticks = iter([0, 31])

    sync_module.time.monotonic = lambda: next(ticks)
    sync_module.time.sleep = lambda seconds: None

    try:
        result = syncer.sync()
    finally:
        sync_module.time.monotonic = original_monotonic
        sync_module.time.sleep = original_sleep

    assert result["failed"] == 1

    manifest = read_manifest(tmp_path / "gemini.json")

    assert "101" in manifest["pending"]
    assert manifest["pending"]["101"]["identifier"] == (
        operation_name
    )


def test_gemini_manifest_rejects_different_store(tmp_path):
    article = make_article()

    syncer, _ = create_gemini_sync(tmp_path, [article])

    syncer.manifest_file.write_text(
        json.dumps({
            "version": 1,
            "file_search_store": "fileSearchStores/another-store",
            "articles": {},
            "pending": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        syncer.sync()
