import json
from types import SimpleNamespace

import pytest

from app.chatbot import OptiBot, SYSTEM_PROMPT


class FakeResponses:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeOpenAI:
    def __init__(self, response=None):
        self.responses = FakeResponses(response)


def make_response(answer="This is a test answer.", annotations=None):
    annotations = annotations or []

    return SimpleNamespace(
        id="resp_test_123",
        output_text=answer,
        output=[
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text",
                        annotations=annotations,
                    )
                ],
            )
        ],
    )


def make_annotation(file_id):
    return SimpleNamespace(
        type="file_citation",
        file_id=file_id,
    )


def create_manifest(tmp_path, articles=None, vector_store_id="vs_test"):
    manifest_file = tmp_path / "manifest.json"

    manifest = {
        "vector_store_id": vector_store_id,
        "articles": articles or {},
    }

    manifest_file.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return manifest_file


def make_article(file_id, title, url, status="completed"):
    return {
        "openai_file_id": file_id,
        "title": title,
        "url": url,
        "status": status,
    }


def create_chatbot(tmp_path, response=None, articles=None):
    client = FakeOpenAI(response)

    manifest_file = create_manifest(
        tmp_path,
        articles=articles,
    )

    chatbot = OptiBot(
        client=client,
        vector_store_id="vs_test",
        manifest_file=manifest_file,
        model="test-model",
    )

    return chatbot, client


def test_chatbot_uses_exact_assignment_system_prompt():
    assert SYSTEM_PROMPT == """You are OptiBot, the customer-support bot for OptiSigns.com.

• Tone: helpful, factual, concise.

• Only answer using the uploaded docs.

• Max 5 bullet points; else link to the doc.

• Cite up to 3 "Article URL:" lines per reply."""


def test_chatbot_requires_vector_store_id(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_VECTOR_STORE_ID", "")

    manifest_file = create_manifest(tmp_path)

    with pytest.raises(
        ValueError,
        match="OPENAI_VECTOR_STORE_ID",
    ):
        OptiBot(
            client=FakeOpenAI(),
            vector_store_id="",
            manifest_file=manifest_file,
        )


def test_chatbot_requires_manifest_file(tmp_path):
    missing_file = tmp_path / "missing_manifest.json"

    with pytest.raises(
        FileNotFoundError,
        match="Manifest file does not exist",
    ):
        OptiBot(
            client=FakeOpenAI(),
            vector_store_id="vs_test",
            manifest_file=missing_file,
        )


def test_chatbot_rejects_manifest_vector_store_mismatch(tmp_path):
    manifest_file = create_manifest(
        tmp_path,
        vector_store_id="vs_different",
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        OptiBot(
            client=FakeOpenAI(),
            vector_store_id="vs_test",
            manifest_file=manifest_file,
        )


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123],
)
def test_ask_rejects_empty_or_invalid_question(tmp_path, question):
    chatbot, client = create_chatbot(tmp_path)

    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        chatbot.ask(question)

    assert client.responses.calls == []


def test_ask_sends_request_to_responses_api(tmp_path):
    response = make_response("You can add a YouTube video.")

    chatbot, client = create_chatbot(
        tmp_path,
        response=response,
    )

    result = chatbot.ask("How do I add a YouTube video?")

    assert result["answer"] == "You can add a YouTube video."
    assert result["citations"] == []
    assert result["response_id"] == "resp_test_123"

    assert len(client.responses.calls) == 1

    request = client.responses.calls[0]

    assert request["model"] == "test-model"
    assert request["instructions"] == SYSTEM_PROMPT
    assert request["input"] == "How do I add a YouTube video?"

    assert request["tools"] == [
        {
            "type": "file_search",
            "vector_store_ids": ["vs_test"],
            "max_num_results": 5,
        }
    ]


def test_ask_extracts_article_citation_from_manifest(tmp_path):
    articles = {
        "article-1": make_article(
            "file_123",
            "How to Add a YouTube Video",
            "https://support.optisigns.com/article-123",
        )
    }

    response = make_response(
        annotations=[make_annotation("file_123")]
    )

    chatbot, _ = create_chatbot(
        tmp_path,
        response=response,
        articles=articles,
    )

    result = chatbot.ask("How do I add a YouTube video?")

    assert result["citations"] == [
        {
            "title": "How to Add a YouTube Video",
            "url": "https://support.optisigns.com/article-123",
        }
    ]


def test_ask_ignores_unknown_file_citations(tmp_path):
    response = make_response(
        annotations=[make_annotation("unknown_file")]
    )

    chatbot, _ = create_chatbot(
        tmp_path,
        response=response,
    )

    result = chatbot.ask("How do I add a YouTube video?")

    assert result["citations"] == []


def test_ask_ignores_duplicate_citations(tmp_path):
    articles = {
        "article-1": make_article(
            "file_123",
            "YouTube Guide",
            "https://support.optisigns.com/article-123",
        )
    }

    response = make_response(
        annotations=[
            make_annotation("file_123"),
            make_annotation("file_123"),
        ]
    )

    chatbot, _ = create_chatbot(
        tmp_path,
        response=response,
        articles=articles,
    )

    result = chatbot.ask("How do I add a YouTube video?")

    assert len(result["citations"]) == 1


def test_ask_returns_at_most_three_unique_citations(tmp_path):
    articles = {
        f"article-{i}": make_article(
            f"file_{i}",
            f"Article {i}",
            f"https://support.optisigns.com/article-{i}",
        )
        for i in range(1, 5)
    }

    response = make_response(
        annotations=[
            make_annotation(f"file_{i}")
            for i in range(1, 5)
        ]
    )

    chatbot, _ = create_chatbot(
        tmp_path,
        response=response,
        articles=articles,
    )

    result = chatbot.ask("How do I add a YouTube video?")

    assert len(result["citations"]) == 3
    assert [
        citation["title"]
        for citation in result["citations"]
    ] == [
        "Article 1",
        "Article 2",
        "Article 3",
    ]


def test_chatbot_only_loads_completed_articles(tmp_path):
    articles = {
        "completed": make_article(
            "file_completed",
            "Completed Article",
            "https://example.com/completed",
            status="completed",
        ),
        "in_progress": make_article(
            "file_in_progress",
            "In Progress Article",
            "https://example.com/in-progress",
            status="in_progress",
        ),
    }

    response = make_response(
        annotations=[
            make_annotation("file_completed"),
            make_annotation("file_in_progress"),
        ]
    )

    chatbot, _ = create_chatbot(
        tmp_path,
        response=response,
        articles=articles,
    )

    result = chatbot.ask("Test question")

    assert result["citations"] == [
        {
            "title": "Completed Article",
            "url": "https://example.com/completed",
        }
    ]
