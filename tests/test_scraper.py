import pytest
from unittest.mock import Mock, patch

from app.scraper import ZendeskScraper


@pytest.fixture
def scraper():
    instance = ZendeskScraper()
    yield instance
    instance.close()


def make_article(
    article_id,
    title="Test Article",
    body="<p>Article content</p>",
    draft=False,
):
    return {
        "id": article_id,
        "title": title,
        "body": body,
        "html_url": f"https://support.optisigns.com/hc/articles/{article_id}",
        "updated_at": "2026-12-22T10:00:00Z",
        "draft": draft,
    }


def test_scraper_initializes_session(scraper):
    assert scraper.session is not None
    assert (
        scraper.session.headers["User-Agent"]
        == "QuietOrbitKnowledgeBot/1.0"
    )
    assert (
        scraper.session.headers["Accept"]
        == "application/json"
    )


def test_get_returns_json(scraper):
    response = Mock()
    response.json.return_value = {"articles": []}

    with patch.object(
        scraper.session,
        "get",
        return_value=response,
    ) as mock_get:
        result = scraper._get(
            "https://support.optisigns.com/api/v2/test.json"
        )

    assert result == {"articles": []}
    response.raise_for_status.assert_called_once()
    mock_get.assert_called_once()


@pytest.mark.parametrize(
    "url",
    [
        "http://support.optisigns.com/api/test",
        "https://example.com/api/test",
        "https://malicious.com/api/test",
    ],
)
def test_get_rejects_unsafe_urls(scraper, url):
    with patch.object(scraper.session, "get") as mock_get:
        with pytest.raises(ValueError):
            scraper._get(url)

    mock_get.assert_not_called()


def test_get_raises_http_error(scraper):
    response = Mock()
    response.raise_for_status.side_effect = Exception("HTTP error")

    with patch.object(
        scraper.session,
        "get",
        return_value=response,
    ):
        with pytest.raises(Exception, match="HTTP error"):
            scraper._get(
                "https://support.optisigns.com/api/v2/test.json"
            )


def test_fetch_articles_returns_published_articles(scraper):
    articles = [
        make_article(1),
        make_article(2),
        make_article(3, draft=True),
        make_article(4, body=""),
    ]

    response = {
        "articles": articles,
        "next_page": None,
    }

    with patch.object(scraper, "_get", return_value=response):
        result = scraper.fetch_articles()

    assert len(result) == 2
    assert [article["id"] for article in result] == [1, 2]


def test_fetch_articles_removes_duplicate_ids(scraper):
    articles = [
        make_article(1),
        make_article(2),
        make_article(1, title="Duplicate Article"),
    ]

    response = {
        "articles": articles,
        "next_page": None,
    }

    with patch.object(scraper, "_get", return_value=response):
        result = scraper.fetch_articles()

    assert len(result) == 2
    assert [article["id"] for article in result] == [1, 2]


def test_fetch_articles_handles_pagination(scraper):
    page_one = {
        "articles": [
            make_article(1),
            make_article(2),
        ],
        "next_page": (
            "https://support.optisigns.com/api/v2/page2.json"
        ),
    }

    page_two = {
        "articles": [
            make_article(3),
        ],
        "next_page": None,
    }

    with patch.object(
        scraper,
        "_get",
        side_effect=[page_one, page_two],
    ) as mock_get, patch("app.scraper.time.sleep"):
        result = scraper.fetch_articles()

    assert len(result) == 3
    assert [article["id"] for article in result] == [1, 2, 3]
    assert mock_get.call_count == 2


def test_fetch_articles_respects_limit(scraper):
    response = {
        "articles": [
            make_article(1),
            make_article(2),
            make_article(3),
        ],
        "next_page": (
            "https://support.optisigns.com/api/v2/page2.json"
        ),
    }

    with patch.object(
        scraper,
        "_get",
        return_value=response,
    ) as mock_get:
        result = scraper.fetch_articles(limit=2)

    assert len(result) == 2
    assert [article["id"] for article in result] == [1, 2]
    assert mock_get.call_count == 1


def test_fetch_articles_returns_empty_list(scraper):
    response = {
        "articles": [],
        "next_page": None,
    }

    with patch.object(scraper, "_get", return_value=response):
        result = scraper.fetch_articles()

    assert result == []


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Hello World", "hello-world"),
        ("OptiSigns AI Tools", "optisigns-ai-tools"),
        ("  Multiple   Spaces  ", "multiple-spaces"),
        ("Article_With_Underscores", "article-with-underscores"),
        ("Special @#$ Characters!", "special-characters"),
        ("", "untitled"),
        ("---", "untitled"),
    ],
)
def test_slugify(title, expected):
    assert ZendeskScraper.slugify(title) == expected


def test_close_closes_session(scraper):
    with patch.object(scraper.session, "close") as mock_close:
        scraper.close()

    mock_close.assert_called_once()
