import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.config import GEMINI_MANIFEST_FILE, OPENAI_MANIFEST_FILE, PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.

• Tone: helpful, factual, concise.

• Only answer using the uploaded docs.

• Max 5 bullet points; else link to the doc.

• Cite up to 3 "Article URL:" lines per reply."""


class OptiBot:
    """OptiSigns support chatbot using OpenAI Responses API."""

    def __init__(self, client=None, vector_store_id=None, manifest_file=None, model=None):
        self.client = client or OpenAI()

        self.vector_store_id = (vector_store_id or os.getenv("OPENAI_VECTOR_STORE_ID", "").strip())

        self.model = (model or os.getenv("OPENAI_MODEL", "gpt-6.3-astra").strip())

        self.manifest_file = Path(manifest_file or OPENAI_MANIFEST_FILE)

        if not self.vector_store_id:
            raise ValueError("OPENAI_VECTOR_STORE_ID is missing from .env")

        if not self.manifest_file.exists():
            raise FileNotFoundError(f"Manifest file does not exist: {self.manifest_file}")

        self.articles_by_file_id = self._load_articles()

    def _load_articles(self):
        """Build a lookup from OpenAI file IDs to article metadata."""

        with self.manifest_file.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        saved_store_id = manifest.get("vector_store_id")

        if saved_store_id and saved_store_id != self.vector_store_id:
            raise ValueError("Manifest Vector Store ID does not match .env")

        articles_by_file_id = {}

        for article in manifest.get("articles", {}).values():
            file_id = article.get("openai_file_id")

            if file_id and article.get("status") == "completed":
                articles_by_file_id[file_id] = article

        return articles_by_file_id

    def _extract_citations(self, response):
        """Extract at most three unique article citations."""

        citations = []
        seen_file_ids = set()

        for item in response.output:
            if getattr(item, "type", None) != "message":
                continue

            for content in getattr(item, "content", []):
                if getattr(content, "type", None) != "output_text":
                    continue

                for annotation in getattr(content, "annotations", []):
                    if getattr(annotation, "type", None) != "file_citation":
                        continue

                    file_id = getattr(annotation, "file_id", None)

                    if not file_id or file_id in seen_file_ids:
                        continue

                    article = self.articles_by_file_id.get(file_id)

                    if not article:
                        logger.warning("Citation file ID not found in manifest: %s", file_id)
                        continue

                    seen_file_ids.add(file_id)

                    citations.append({
                        "title": article.get("title", "OptiSigns Support Article"),
                        "url": article.get("url"),
                    })

                    if len(citations) == 3:
                        return citations

        return citations

    def ask(self, question):
        """Generate an answer using the OpenAI knowledge base."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        logger.info("Processing OpenAI question: %s", question)

        response = self.client.responses.create(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            input=question.strip(),
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [self.vector_store_id],
                    "max_num_results": 5,
                }
            ],
        )

        result = {
            "answer": response.output_text.strip(),
            "citations": self._extract_citations(response),
            "response_id": response.id,
        }

        logger.info("OpenAI question answered. Citations: %d", len(result["citations"]))

        return result


class GeminiOptiBot:
    """OptiSigns support chatbot using Gemini File Search."""

    def __init__(self, client=None, file_search_store=None, manifest_file=None, model=None):
        from google import genai

        self.client = client or genai.Client()

        self.file_search_store = (file_search_store or os.getenv("GEMINI_FILE_SEARCH_STORE", "").strip())

        self.model = (model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())

        self.manifest_file = Path(manifest_file or GEMINI_MANIFEST_FILE)

        if not self.file_search_store:
            raise ValueError("GEMINI_FILE_SEARCH_STORE is missing from .env")

        if not self.manifest_file.exists():
            raise FileNotFoundError(f"Manifest file does not exist: {self.manifest_file}")

        self.articles_by_filename = self._load_articles()

    def _load_articles(self):
        """Build a lookup from Gemini document names and filenames."""

        with self.manifest_file.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        saved_store_id = manifest.get("file_search_store")

        if saved_store_id and saved_store_id != self.file_search_store:
            raise ValueError("Manifest File Search Store does not match .env")

        articles_by_filename = {}

        for article in manifest.get("articles", {}).values():
            if article.get("status") != "completed":
                continue

            markdown_file = article.get("markdown_file")

            if markdown_file:
                articles_by_filename[Path(markdown_file).name.lower()] = article
                articles_by_filename[Path(markdown_file).stem.lower()] = article

            document_name = article.get("gemini_document_name")

            if document_name:
                articles_by_filename[document_name.lower()] = article

        return articles_by_filename

    def _extract_citations(self, response):
        """Extract up to three unique sources from Gemini grounding."""

        citations = []
        seen = set()

        candidates = getattr(response, "candidates", None) or []

        for candidate in candidates:
            grounding = getattr(candidate, "grounding_metadata", None)

            if not grounding:
                continue

            chunks = getattr(grounding, "grounding_chunks", None) or []

            for chunk in chunks:
                context = getattr(chunk, "retrieved_context", None)

                if not context:
                    continue

                source_title = (getattr(context, "title", None) or "").strip()

                if not source_title:
                    continue

                filename = Path(source_title).name.lower()
                stem = Path(source_title).stem.lower()

                article = (self.articles_by_filename.get(filename) or self.articles_by_filename.get(stem))

                if article:
                    key = article.get("url") or filename

                    if key in seen:
                        continue

                    citation = {
                        "title": article.get("title", source_title),
                        "url": article.get("url"),
                    }
                else:
                    logger.warning("Gemini grounding source not found in manifest: %s", source_title)

                    key = source_title

                    if key in seen:
                        continue

                    citation = {
                        "title": source_title,
                        "url": None,
                    }

                seen.add(key)
                citations.append(citation)

                if len(citations) == 3:
                    return citations

        return citations

    def ask(self, question):
        """Generate an answer using the Gemini File Search Store."""

        from google.genai import types

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        logger.info("Processing Gemini question: %s", question)

        response = self.client.models.generate_content(
            model=self.model,
            contents=question.strip(),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=[
                    types.Tool(
                        file_search=types.FileSearch(
                            file_search_store_names=[
                                self.file_search_store
                            ]
                        )
                    )
                ],
            ),
        )

        citations = self._extract_citations(response)

        result = {
            "answer": (response.text or "").strip(),
            "citations": citations,
            "response_id": None,
        }

        logger.info("Gemini question answered. Citations: %d", len(citations))

        return result


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    provider = os.getenv("AI_PROVIDER", "openai").strip().lower()

    if provider == "openai":
        chatbot = OptiBot()
    elif provider == "gemini":
        chatbot = GeminiOptiBot()
    else:
        raise ValueError(f"Unsupported AI_PROVIDER: {provider}")

    print("\n================================")
    print("             OptiBot")
    print("================================")
    print(f"Provider: {provider}")
    print("Ask questions about OptiSigns.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()

            if question.lower() in {"exit", "quit"}:
                print("OptiBot: Goodbye!")
                break

            if not question:
                continue

            result = chatbot.ask(question)

            print(f"\nOptiBot: {result['answer']}")

            if result["citations"]:
                print("\nSources:")

                for index, citation in enumerate(result["citations"], start=1):
                    print(f"[{index}] {citation['title']}")

                    if citation["url"]:
                        print(f"    Article URL: {citation['url']}")

            print()

        except KeyboardInterrupt:
            print("\nOptiBot: Goodbye!")
            break

        except Exception:
            logger.exception("Chatbot request failed.")
            print("\nOptiBot: Sorry, something went wrong.\n")


if __name__ == "__main__":
    main()
