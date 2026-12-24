import re

from bs4 import BeautifulSoup, NavigableString
from markdownify import markdownify


class MarkdownConverter:
    """Convert Zendesk article HTML into clean Markdown."""

    REMOVE_TAGS = [
        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "button",
        "form",
    ]

    REMOVE_SELECTORS = [
        ".advertisement",
        ".ads",
        ".article-votes",
    ]

    CALLOUT_LABELS = {
        "NOTE",
        "TIP",
        "WARNING",
        "IMPORTANT",
        "CAUTION",
    }

    @classmethod
    def clean_html(cls, html: str) -> str:
        soup = BeautifulSoup(html or "", "html.parser")

        # Remove irrelevant HTML elements.
        for tag in cls.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()

        for selector in cls.REMOVE_SELECTORS:
            for element in soup.select(selector):
                element.decompose()

        # Convert Zendesk callout tables into blockquotes.
        for table in soup.find_all("table"):
            first_cell = table.find(["th", "td"])

            if not first_cell:
                continue

            label = first_cell.get_text(" ", strip=True).upper()

            if label not in cls.CALLOUT_LABELS:
                continue

            blockquote = soup.new_tag("blockquote")

            heading = soup.new_tag("strong")
            heading.string = label
            blockquote.append(heading)

            for cell in table.find_all(["td", "th"]):
                if cell == first_cell:
                    continue

                content = cell.decode_contents().strip()

                if content:
                    paragraph = soup.new_tag("p")
                    paragraph.append(BeautifulSoup(content, "html.parser"))
                    blockquote.append(paragraph)

            table.replace_with(blockquote)

        # Preserve video references.
        for video in soup.find_all("video"):
            video_url = (video.get("src") or "").strip()
            video_title = (video.get("title") or "").strip()

            # Some videos store their URL in a nested source tag.
            if not video_url:
                source = video.find("source")

                if source:
                    video_url = (source.get("src") or "").strip()

            # Use the title as the link text.
            if video_url:
                link = soup.new_tag("a", href=video_url)
                link.string = video_title or "Watch video"

                paragraph = soup.new_tag("p")
                paragraph.append("Video: ")
                paragraph.append(link)

                video.replace_with(paragraph)

            elif video_title:
                paragraph = soup.new_tag("p")
                paragraph.string = f"Video: {video_title}"
                video.replace_with(paragraph)

            else:
                video.decompose()

        # Preserve useful image descriptions.
        for img in soup.find_all("img"):
            alt = (img.get("alt") or "").strip()
            parent_link = img.find_parent("a")

            if alt:
                img.replace_with(NavigableString(f"[Image: {alt}]"))
            else:
                img.decompose()

            # Remove the parent link if it no longer contains useful content.
            if parent_link and not parent_link.get_text(" ", strip=True):
                parent_link.decompose()

        # Remove empty links.
        for link in soup.find_all("a"):
            if not link.get_text(" ", strip=True):
                if not link.find(["img", "svg", "video", "iframe"]):
                    link.decompose()

        # Remove empty containers.
        for element in soup.find_all(["div", "span"]):
            if (not element.get_text(strip=True) and not element.find(["img", "svg", "video", "iframe"])):
                element.decompose()

        return str(soup)

    @classmethod
    def convert(cls, html: str) -> str:
        cleaned_html = cls.clean_html(html)

        result = markdownify(cleaned_html, heading_style="ATX", bullets="-", strip=[])

        # Normalize whitespace.
        result = result.replace("\r\n", "\n")
        result = re.sub(r"[ \t]+\n", "\n", result)
        result = re.sub(r"\n{3,}", "\n\n", result)

        return result.strip()

    @classmethod
    def convert_article(cls, article: dict) -> str:
        title = article.get("title", "Untitled")
        article_url = article.get("html_url", "")
        article_id = article.get("id", "")
        updated_at = article.get("updated_at", "")

        content = cls.convert(article.get("body", ""))

        return f"""# {title}

Article URL: {article_url}

Article ID: {article_id}

Last Updated: {updated_at}

---

{content}
"""
