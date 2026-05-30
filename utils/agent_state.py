"""Structured handoff objects between pipeline agents."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class ExtractionResult:
    """Output from Agent 1 (entity extraction)."""

    entities: list[dict[str, str]]
    key_sentences: list[str]
    raw_output: str
    title: str = ""
    url: str = ""
    article_summary: str = ""
    main_events: list[str] = field(default_factory=list)

    def to_prompt_block(self) -> str:
        """Structured context for downstream agents (no full article body)."""
        lines = [
            "--- Agent 1: Extraction (structured) ---",
            f"Title: {self.title}" if self.title else "",
            f"URL: {self.url}" if self.url else "",
        ]
        lines = [ln for ln in lines if ln]

        if self.article_summary:
            lines.extend(["", "Summary:", self.article_summary])

        if self.entities:
            lines.append("")
            lines.append("Entities:")
            by_label: dict[str, list[str]] = {}
            for ent in self.entities:
                label = ent.get("label", "MISC")
                text = ent.get("text", "")
                if text:
                    by_label.setdefault(label, []).append(text)
            for label, texts in sorted(by_label.items()):
                unique = sorted(set(texts))[:12]
                lines.append(f"  {label}: {', '.join(unique)}")

        if self.main_events:
            lines.extend(["", "Main events:"])
            for ev in self.main_events[:8]:
                lines.append(f"  - {ev}")

        if self.key_sentences:
            lines.extend(["", "Key sentences (use as Action Input for classification):"])
            for i, sent in enumerate(self.key_sentences, start=1):
                lines.append(f"  {i}. {sent}")

        return "\n".join(lines)


@dataclass
class ClassificationResult:
    """Output from Agent 2 (topic, sentiment, impact classification)."""

    topic: str
    sentiment: str
    impact_label: str
    raw_output: str
    sentiment_score: float | None = None
    topic_score: float | None = None
    impact_dimensions: list[dict[str, str | float]] = field(default_factory=list)

    def to_prompt_block(self) -> str:
        lines = [
            "--- Agent 2: Classification (structured) ---",
            f"Topic: {self.topic}" + (f" (score {self.topic_score})" if self.topic_score else ""),
            f"Sentiment: {self.sentiment}"
            + (f" (score {self.sentiment_score})" if self.sentiment_score else ""),
            f"Primary impact dimension: {self.impact_label}",
        ]
        if self.impact_dimensions:
            lines.append("Impact dimensions:")
            for dim in self.impact_dimensions[:5]:
                label = dim.get("label", "")
                score = dim.get("score", "")
                lines.append(f"  - {label}: {score}")
        lines.extend(["", "Agent 2 narrative:", self.raw_output.strip()])
        return "\n".join(lines)


def _extract_json_block(text: str, key: str | None = None) -> dict | list | None:
    """Find first JSON object/array in text, optionally requiring a key."""
    patterns = [
        r"ENTITIES_JSON:\s*(\{[\s\S]*?\})",
        r"```json\s*(\{[\s\S]*?\})\s*```",
        r"(\{[^{}]*\"entities\"[^{}]*(?:\{[\s\S]*?\}[^{}]*)*\})",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            try:
                data = json.loads(match.group(1))
                if key is None or (isinstance(data, dict) and key in data):
                    return data
            except json.JSONDecodeError:
                continue

    for match in re.finditer(r"\{[\s\S]*?\}", text):
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and (key is None or key in data):
                return data
        except json.JSONDecodeError:
            continue
    return None


def _parse_key_sentences(text: str) -> list[str]:
    section = re.search(
        r"KEY_SENTENCES:\s*([\s\S]*?)(?=\n(?:MAIN_EVENTS|ENTITIES_JSON|TOPIC:|$)|\Z)",
        text,
        re.IGNORECASE,
    )
    block = section.group(1) if section else text
    sentences: list[str] = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
        cleaned = re.sub(r"^[-*]\s*", "", cleaned).strip()
        if len(cleaned) > 20 and cleaned not in sentences:
            sentences.append(cleaned)
        if len(sentences) >= 5:
            break
    return sentences


def _entities_from_spacy_json(data: dict) -> list[dict[str, str]]:
    entities: list[dict[str, str]] = []
    raw = data.get("entities", {})
    if isinstance(raw, dict):
        for label, texts in raw.items():
            if isinstance(texts, list):
                for t in texts:
                    if isinstance(t, str) and t.strip():
                        entities.append({"label": str(label), "text": t.strip()})
    return entities


def parse_extraction_result(
    raw_output: str,
    *,
    title: str = "",
    url: str = "",
) -> ExtractionResult:
    """Parse Agent 1 Final Answer into ExtractionResult."""
    entities: list[dict[str, str]] = []
    data = _extract_json_block(raw_output, "entities")
    if isinstance(data, dict):
        entities = _entities_from_spacy_json(data)

    key_sentences = _parse_key_sentences(raw_output)

    summary_match = re.search(
        r"(?:article\s+)?summary:\s*([\s\S]*?)(?=\n(?:KEY_SENTENCES|MAIN_EVENTS|ENTITIES)|\Z)",
        raw_output,
        re.IGNORECASE,
    )
    article_summary = summary_match.group(1).strip() if summary_match else ""

    events: list[str] = []
    events_match = re.search(
        r"MAIN_EVENTS:\s*([\s\S]*?)(?=\n(?:KEY_SENTENCES|ENTITIES)|\Z)",
        raw_output,
        re.IGNORECASE,
    )
    if events_match:
        for line in events_match.group(1).splitlines():
            line = re.sub(r"^[-*\d\.\)]\s*", "", line.strip())
            if len(line) > 10:
                events.append(line)

    if not key_sentences and article_summary:
        for sent in re.split(r"(?<=[.!?])\s+", article_summary):
            sent = sent.strip()
            if len(sent) > 30:
                key_sentences.append(sent)
            if len(key_sentences) >= 5:
                break

    return ExtractionResult(
        entities=entities,
        key_sentences=key_sentences,
        raw_output=raw_output,
        title=title,
        url=url,
        article_summary=article_summary,
        main_events=events,
    )


def _field_value(text: str, name: str) -> str:
    match = re.search(
        rf"^{name}:\s*(.+)$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    return match.group(1).strip() if match else ""


def parse_classification_result(raw_output: str) -> ClassificationResult:
    """Parse Agent 2 Final Answer into ClassificationResult."""
    topic = _field_value(raw_output, "TOPIC") or "unknown"
    sentiment = _field_value(raw_output, "SENTIMENT") or "unknown"
    impact_label = _field_value(raw_output, "IMPACT_LABEL") or _field_value(
        raw_output, "PRIMARY_IMPACT"
    ) or "unknown"

    topic_score: float | None = None
    sentiment_score: float | None = None
    ts = re.search(r"topic[_\s]?score[:\s]+([\d.]+)", raw_output, re.I)
    if ts:
        try:
            topic_score = float(ts.group(1))
        except ValueError:
            pass
    ss = re.search(r"sentiment[_\s]?score[:\s]+([\d.]+)", raw_output, re.I)
    if ss:
        try:
            sentiment_score = float(ss.group(1))
        except ValueError:
            pass

    impact_dimensions: list[dict[str, str | float]] = []
    impact_json = _extract_json_block(raw_output)
    if isinstance(impact_json, dict) and "impact_dimensions" in impact_json:
        impact_dimensions = impact_json["impact_dimensions"]  # type: ignore[assignment]

    return ClassificationResult(
        topic=topic,
        sentiment=sentiment,
        impact_label=impact_label,
        raw_output=raw_output,
        topic_score=topic_score,
        sentiment_score=sentiment_score,
        impact_dimensions=impact_dimensions,
    )
