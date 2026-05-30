"""Sentence Transformers tool for embeddings and semantic similarity."""

from __future__ import annotations

import json
import re

from langchain_core.tools import tool

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _parse_texts_input(texts: str) -> list[str]:
    """Parse agent input: JSON array, pipe-separated, or newline-separated."""
    raw = texts.strip()
    if not raw:
        return []

    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except json.JSONDecodeError:
            pass

    if "|||" in raw:
        parts = raw.split("|||")
    elif "\n---\n" in raw:
        parts = raw.split("\n---\n")
    else:
        parts = re.split(r"\n(?=[A-Z])", raw)

    cleaned = [p.strip() for p in parts if len(p.strip()) > 15]
    if len(cleaned) >= 2:
        return cleaned[:8]

    # Single block: split into sentences for comparison
    sentences = re.split(r"(?<=[.!?])\s+", raw)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 30]
    if len(sentences) >= 2:
        return sentences[:6]
    return [raw[:2000]] if raw else []


@tool
def sentence_embed(texts: str) -> str:
    """Generate sentence embeddings and compute semantic similarity between text segments.

    Use for comparing article passages, entity-context phrases, or related statements.
    Input can be:
    - JSON array of strings
    - Multiple segments separated by |||
    - A single long text (will split into sentences for pairwise similarity)

    Args:
        texts: One or more text segments to embed and compare.

    Returns:
        JSON with embedding dimension, segment count, and pairwise similarity scores.
    """
    segments = _parse_texts_input(texts)
    if not segments:
        return json.dumps({"error": "No valid text segments provided."})

    segments = [s[:1500] for s in segments[:8]]
    model = _get_model()
    embeddings = model.encode(segments, convert_to_tensor=False)

    similarities = []
    if len(segments) >= 2:
        from sentence_transformers import util

        emb_tensor = model.encode(segments, convert_to_tensor=True)
        cos_matrix = util.cos_sim(emb_tensor, emb_tensor)
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                sim = float(cos_matrix[i][j])
                similarities.append(
                    {
                        "segment_a": segments[i][:80] + ("..." if len(segments[i]) > 80 else ""),
                        "segment_b": segments[j][:80] + ("..." if len(segments[j]) > 80 else ""),
                        "similarity": round(sim, 4),
                    }
                )
        similarities.sort(key=lambda x: x["similarity"], reverse=True)

    result = {
        "segment_count": len(segments),
        "embedding_dimension": len(embeddings[0]) if len(embeddings) else 0,
        "segments_preview": [s[:120] + "..." if len(s) > 120 else s for s in segments],
        "pairwise_similarities": similarities[:10],
        "max_similarity": similarities[0]["similarity"] if similarities else None,
        "min_similarity": similarities[-1]["similarity"] if similarities else None,
    }
    return json.dumps(result, ensure_ascii=False)
