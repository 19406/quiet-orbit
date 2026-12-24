# Quiet Orbit — OptiBot Mini-Clone

A lightweight support assistant that scrapes OptiSigns Help Center articles, converts them into Markdown, and uses retrieval-augmented generation (RAG) to answer support questions with source URLs.

## Features

- Scrapes OptiSigns Help Center articles through the Zendesk API.
- Converts article content into clean Markdown while removing navigation and advertisements.
- Supports OpenAI Vector Store and Google Gemini File Search.
- Uses SHA-256 content hashes to detect new, updated, and unchanged articles.
- Maintains provider-specific manifests to track synchronization status.
- Answers questions using retrieved documentation and includes article URL citations.

## Setup

Requirements: Python 3.13+

```bash
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
```

Create a `.env` file based on `.env.sample` and configure the credentials for your chosen provider:

```env
AI_PROVIDER=gemini

GEMINI_API_KEY=your_api_key
GEMINI_FILE_SEARCH_STORE=your_file_search_store
GEMINI_MODEL=gemini-3.5-flash-lite

# Or configure OpenAI:
OPENAI_API_KEY=your_api_key
OPENAI_VECTOR_STORE_ID=your_vector_store_id
```

Never commit `.env` or API keys.

## Run locally

Run the scraper and synchronization workflow:

```bash
python main.py
```

Start the interactive assistant:

```bash
python -m app.chatbot
```

Run automated tests:

```bash
pytest -q
```

## Architecture and indexing

Articles are stored as individual Markdown files in `data/articles/`. Provider-specific manifests are stored in `data/manifests/`.

SHA-256 hashes are used to identify content changes. Only new or updated articles are uploaded; unchanged articles are skipped. Chunking is delegated to the selected provider's managed retrieval service rather than implemented as a custom local chunking pipeline.

## Verification

- 399 articles scraped and converted to Markdown.
- OpenAI Vector Store synchronization completed for 399 articles.
- Gemini File Search upload and retrieval verified with a 3-article test batch.
- Repeated synchronization verified that unchanged articles are skipped.
- Automated tests passed.
- Gemini chatbot successfully answered a support question with a cited article URL.

## Limitations

The full Gemini synchronization of all 399 articles and scheduled cloud deployment were not completed within the time limit. The required YouTube-video sample screenshot and production daily-job log link are also not available. These items were intentionally left out rather than represented as completed.

