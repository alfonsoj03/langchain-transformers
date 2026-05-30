"""Article extraction tool using requests, BeautifulSoup, and trafilatura."""

from __future__ import annotations

import json
import re

import requests
import trafilatura
from bs4 import BeautifulSoup
from langchain_core.tools import tool


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _normalize_url(url: str) -> str:
    """Accept plain URLs or JSON/dict-style strings from ReAct tool input."""
    raw = url.strip()
    if not raw:
        raise ValueError("URL is empty.")

    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("url"):
                raw = str(parsed["url"]).strip()
        except json.JSONDecodeError:
            pass

    match = re.search(r"https?://[^\s\"'}]+", raw)
    if match:
        raw = match.group(0).rstrip(".,;)")

    if not raw.startswith(("http://", "https://")):
        raise ValueError(
            f"Invalid URL input. Pass only an https://... string, not JSON. Got: {raw[:120]!r}"
        )
    return raw


@tool
def extract_article(url: str) -> str:
    """Retrieve and extract the main textual content from a news article URL.

    Use this tool first when you need the article body from a URL.
    Action Input must be ONLY the URL string (e.g. https://example.com/article),
    NOT a JSON object.

    Args:
        url: The news article URL to fetch and extract.

    Returns:
        JSON string with title, text, word_count, and url.
    """
    try:
        url = _normalize_url(url)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; NewsIntelligenceAnalyzer/1.0; +https://example.com/bot)"
        )
    }
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    html = response.text

    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        output_format="txt",
    )
    title = trafilatura.extract_metadata(html).title if html else None

    if not extracted or len(extracted.strip()) < 100:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        paragraphs = [
            p.get_text(strip=True)
            for p in soup.find_all(["p", "article"])
            if len(p.get_text(strip=True)) > 40
        ]
        extracted = " ".join(paragraphs)
        if not title:
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else None

    text = _clean_text(extracted or "")
    if len(text) < 50:
        return json.dumps(
            {
                "error": "Could not extract sufficient article text from URL.",
                "url": url,
                "text": text,
            }
        )

    # Cap length for downstream NLP tools
    max_chars = 12000
    if len(text) > max_chars:
        text = text[:max_chars] + "..."

    result = {
        "url": url,
        "title": title or "Unknown",
        "text": text,
        "word_count": len(text.split()),
    }
    return json.dumps(result, ensure_ascii=False)
