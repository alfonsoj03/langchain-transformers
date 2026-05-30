"""Pre-extracted article payload shared across agents."""

from __future__ import annotations

import json
from dataclasses import dataclass

from tools.article_extractor import extract_article


@dataclass
class ArticleContext:
    url: str
    title: str
    text: str
    word_count: int
    raw_json: str

    def prompt_block(self, max_chars: int = 8000) -> str:
        body = self.text if len(self.text) <= max_chars else self.text[:max_chars] + "\n... (truncated)"
        return (
            f"Title: {self.title}\n"
            f"URL: {self.url}\n"
            f"Word count: {self.word_count}\n\n"
            f"Article text:\n{body}"
        )

    def article_body_block(self, max_chars: int = 8000) -> str:
        """Article body labelled for use as tool input."""
        body = self.text if len(self.text) <= max_chars else self.text[:max_chars] + "\n... (truncated)"
        return f"Article body:\n{body}"


def pre_extract_article(url: str) -> ArticleContext:
    """Fetch article once before agents run (not via ReAct)."""
    raw = extract_article.invoke({"url": url})
    data = json.loads(raw)
    if data.get("error"):
        raise RuntimeError(f"Article extraction failed: {data['error']}")
    return ArticleContext(
        url=data.get("url", url),
        title=data.get("title", "Unknown"),
        text=data.get("text", ""),
        word_count=int(data.get("word_count", 0)),
        raw_json=raw,
    )
