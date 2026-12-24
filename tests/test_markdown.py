import pytest

from app.markdown_converter import MarkdownConverter


def test_convert_empty_html():
    result = MarkdownConverter.convert("")

    assert result == ""


def test_convert_heading():
    html = "<h2>Getting Started</h2>"

    result = MarkdownConverter.convert(html)

    assert "## Getting Started" in result


def test_convert_paragraph():
    html = "<p>Hello OptiSigns</p>"

    result = MarkdownConverter.convert(html)

    assert "Hello OptiSigns" in result


def test_convert_bold_and_italic():
    html = "<p><strong>Bold</strong> and <em>Italic</em></p>"

    result = MarkdownConverter.convert(html)

    assert "**Bold**" in result
    assert "*Italic*" in result


def test_convert_unordered_list():
    html = """
    <ul>
        <li>First item</li>
        <li>Second item</li>
    </ul>
    """

    result = MarkdownConverter.convert(html)

    assert "- First item" in result
    assert "- Second item" in result


def test_convert_ordered_list():
    html = """
    <ol>
        <li>First step</li>
        <li>Second step</li>
    </ol>
    """

    result = MarkdownConverter.convert(html)

    assert "1. First step" in result
    assert "2. Second step" in result


def test_convert_link():
    html = '<a href="https://example.com">Example</a>'

    result = MarkdownConverter.convert(html)

    assert "[Example](https://example.com)" in result


def test_convert_image_with_alt():
    html = """
    <img
        src="https://example.com/image.png"
        alt="OptiSigns dashboard"
    />
    """

    result = MarkdownConverter.convert(html)

    assert "[Image: OptiSigns dashboard]" in result


def test_remove_image_without_alt():
    html = """
    <p>Before image</p>
    <img src="https://example.com/image.png" />
    <p>After image</p>
    """

    result = MarkdownConverter.convert(html)

    assert "Before image" in result
    assert "After image" in result
    assert "https://example.com/image.png" not in result


def test_remove_empty_links():
    html = """
    <p>Useful content</p>
    <a href="https://example.com"></a>
    """

    result = MarkdownConverter.convert(html)

    assert "Useful content" in result
    assert "https://example.com" not in result


def test_convert_video():
    html = """
    <video
        controls="controls"
        src="https://example.com/video.mp4"
        title="How to use OptiSigns"
    ></video>
    """

    result = MarkdownConverter.convert(html)

    assert (
        "Video: [How to use OptiSigns]"
        "(https://example.com/video.mp4)"
    ) in result


def test_convert_video_with_source_tag():
    html = """
    <video title="Product tutorial">
        <source src="https://example.com/tutorial.mp4" />
    </video>
    """

    result = MarkdownConverter.convert(html)

    assert (
        "Video: [Product tutorial]"
        "(https://example.com/tutorial.mp4)"
    ) in result


@pytest.mark.parametrize(
    "label",
    ["NOTE", "TIP", "WARNING", "IMPORTANT", "CAUTION"],
)
def test_convert_callout(label):
    html = f"""
    <table>
        <tr>
            <td>{label}</td>
            <td>This is an important message.</td>
        </tr>
    </table>
    """

    result = MarkdownConverter.convert(html)

    assert f"**{label}**" in result
    assert "This is an important message." in result
    assert ">" in result


def test_remove_irrelevant_tags():
    html = """
    <p>Useful content</p>
    <script>alert("test")</script>
    <style>.test { color: red; }</style>
    <button>Click me</button>
    <footer>Footer content</footer>
    """

    result = MarkdownConverter.convert(html)

    assert "Useful content" in result
    assert "alert" not in result
    assert "color: red" not in result
    assert "Click me" not in result
    assert "Footer content" not in result


def test_remove_irrelevant_selectors():
    html = """
    <p>Article content</p>
    <div class="advertisement">Advertisement</div>
    <div class="ads">Ads content</div>
    <div class="article-votes">Was this helpful?</div>
    """

    result = MarkdownConverter.convert(html)

    assert "Article content" in result
    assert "Advertisement" not in result
    assert "Ads content" not in result
    assert "Was this helpful?" not in result


def test_normalize_whitespace():
    html = """
    <p>First paragraph</p>




    <p>Second paragraph</p>
    """

    result = MarkdownConverter.convert(html)

    assert "\n\n\n" not in result
    assert "First paragraph" in result
    assert "Second paragraph" in result


def test_convert_article_metadata():
    article = {
        "id": 12345,
        "title": "Test Article",
        "html_url": "https://example.com/article",
        "updated_at": "2026-12-15T10:00:00Z",
        "body": "<p>Article content</p>",
    }

    result = MarkdownConverter.convert_article(article)

    assert "# Test Article" in result
    assert "Article URL: https://example.com/article" in result
    assert "Article ID: 12345" in result
    assert "Last Updated: 2026-12-15T10:00:00Z" in result
    assert "Article content" in result
