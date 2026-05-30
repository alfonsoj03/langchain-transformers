"""Hugging Face Transformers tool for classification and sentiment."""

from __future__ import annotations

import json
import re

from langchain_core.tools import tool

_sentiment_pipeline = None
_zero_shot_pipeline = None


def _truncate(text: str, max_chars: int = 4000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def _get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        from transformers import pipeline

        _sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            truncation=True,
            max_length=512,
        )
    return _sentiment_pipeline


def _get_zero_shot_pipeline():
    global _zero_shot_pipeline
    if _zero_shot_pipeline is None:
        from transformers import pipeline

        _zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            truncation=True,
        )
    return _zero_shot_pipeline


def _parse_classify_input(raw: str) -> tuple[str, str]:
    """Extract task and text from a single ReAct Action Input string."""
    stripped = raw.strip()
    if not stripped:
        return "sentiment", ""

    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                task = str(data.get("task", "sentiment"))
                text = str(data.get("text", data.get("input", "")))
                return task, text
        except json.JSONDecodeError:
            pass

    lines = stripped.splitlines()
    first = lines[0].strip()
    task_match = re.match(
        r"^task\s*[=:]\s*(\w+)",
        first,
        re.IGNORECASE,
    )
    if task_match:
        task = task_match.group(1)
        rest = "\n".join(lines[1:]).strip()
        return task, rest if rest else stripped

    inline_task = re.search(
        r"task\s*[=:]\s*(sentiment|topic|impact|topics|implications|effects)",
        stripped,
        re.IGNORECASE,
    )
    if inline_task:
        task = inline_task.group(1)
        text = re.sub(
            r"task\s*[=:]\s*\w+",
            "",
            stripped,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
        text = re.sub(r"^text\s*[=:]\s*", "", text, flags=re.IGNORECASE).strip()
        return task, text or stripped

    return "sentiment", stripped


def _classify_text(text: str, task: str) -> str:
    text = _truncate(text.strip())
    if len(text) < 10:
        return json.dumps({"error": "Text too short for classification.", "task": task})

    task_normalized = re.sub(r"[^a-z]", "", task.lower())
    if task_normalized in ("sentiment", "sentimentanalysis"):
        pipe = _get_sentiment_pipeline()
        chunks = [text[i : i + 1500] for i in range(0, min(len(text), 4500), 1500)]
        scores = []
        for chunk in chunks[:3]:
            out = pipe(chunk)[0]
            scores.append(
                {
                    "label": out["label"],
                    "score": round(float(out["score"]), 4),
                }
            )
        dominant = max(scores, key=lambda x: x["score"])
        result = {
            "task": "sentiment",
            "overall": dominant,
            "chunk_results": scores,
        }
        return json.dumps(result, ensure_ascii=False)

    if task_normalized in ("topic", "topics", "zeroshot", "classify"):
        labels = [
            "politics",
            "business",
            "technology",
            "health",
            "sports",
            "world news",
            "science",
            "entertainment",
        ]
        pipe = _get_zero_shot_pipeline()
        out = pipe(text[:2000], candidate_labels=labels, multi_label=False)
        result = {
            "task": "topic",
            "top_label": out["labels"][0],
            "top_score": round(float(out["scores"][0]), 4),
            "labels": list(zip(out["labels"][:5], [round(float(s), 4) for s in out["scores"][:5]])),
        }
        return json.dumps(result, ensure_ascii=False)

    if task_normalized in ("impact", "implications", "effects"):
        labels = [
            "economic impact",
            "political impact",
            "social impact",
            "environmental impact",
            "security impact",
            "technological impact",
        ]
        pipe = _get_zero_shot_pipeline()
        out = pipe(text[:2000], candidate_labels=labels, multi_label=True)
        ranked = sorted(
            zip(out["labels"], out["scores"]),
            key=lambda x: x[1],
            reverse=True,
        )[:5]
        result = {
            "task": "impact",
            "impact_dimensions": [
                {"label": label, "score": round(float(score), 4)}
                for label, score in ranked
            ],
        }
        return json.dumps(result, ensure_ascii=False)

    return json.dumps(
        {
            "error": f"Unknown task '{task}'. Use: sentiment, topic, or impact.",
            "task": task,
        }
    )


@tool
def transformers_classify(input: str) -> str:
    """Run Hugging Face Transformers NLP classification on text.

    Action Input format (single string):
    - First line: task=sentiment|topic|impact then article text on following lines, OR
    - JSON: {"task": "impact", "text": "..."}

    Tasks:
    - sentiment: overall sentiment (POSITIVE/NEGATIVE) with confidence
    - topic: zero-shot topic labels (politics, business, technology, health, sports, world)
    - impact: zero-shot impact dimensions (economic, political, social, environmental, security)

    Returns:
        JSON string with classification results.
    """
    task, text = _parse_classify_input(input)
    return _classify_text(text, task)
