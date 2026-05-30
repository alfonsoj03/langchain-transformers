"""spaCy tool for NER and linguistic analysis."""

from __future__ import annotations

import json
import re

from langchain_core.tools import tool

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy

        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.cli import download

            download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _truncate(text: str, max_chars: int = 100000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


@tool
def spacy_ner(text: str) -> str:
    """Extract named entities and basic linguistic features from text using spaCy.

    Use for identifying people, organizations, locations, dates, and other entities.
    Pass the article text or a substantial excerpt (not a URL).

    Args:
        text: The text to analyze for named entities.

    Returns:
        JSON with entities grouped by label, entity counts, and noun chunks sample.
    """
    text = _truncate(text.strip())
    if len(text) < 10:
        return json.dumps({"error": "Text too short for NER analysis.", "entities": {}})

    nlp = _get_nlp()
    doc = nlp(text)

    entities_by_label: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for ent in doc.ents:
        key = (ent.text.strip(), ent.label_)
        if key in seen or len(ent.text.strip()) < 2:
            continue
        seen.add(key)
        entities_by_label.setdefault(ent.label_, []).append(ent.text.strip())

    for label in entities_by_label:
        entities_by_label[label] = sorted(set(entities_by_label[label]))[:25]

    noun_chunks = []
    for chunk in doc.noun_chunks:
        phrase = chunk.text.strip()
        if 3 < len(phrase) < 80 and phrase.lower() not in noun_chunks:
            noun_chunks.append(phrase)
        if len(noun_chunks) >= 15:
            break

    token_count = len([t for t in doc if not t.is_space])
    sentence_count = len(list(doc.sents))

    result = {
        "entities": entities_by_label,
        "entity_count": sum(len(v) for v in entities_by_label.values()),
        "noun_chunks_sample": noun_chunks,
        "token_count": token_count,
        "sentence_count": sentence_count,
    }
    return json.dumps(result, ensure_ascii=False)
