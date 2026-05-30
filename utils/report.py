"""Format final analysis and tool usage reports."""

from __future__ import annotations

from typing import Any

from utils.agent_state import ClassificationResult, ExtractionResult


def format_analysis_report(
    url: str,
    final_report: str,
    extraction: ExtractionResult,
    classification: ClassificationResult,
) -> str:
    """Build the structured analysis report section."""
    lines = [
        "=" * 60,
        "ANALYSIS REPORT",
        "=" * 60,
        "",
        f"Source URL: {url}",
        f"Title: {extraction.title or 'Unknown'}",
        "",
        "--- Agent 1 (Extraction & Entities) ---",
        extraction.raw_output.strip(),
        "",
        "--- Agent 2 (Classification) ---",
        f"Topic: {classification.topic}",
        f"Sentiment: {classification.sentiment}",
        f"Impact: {classification.impact_label}",
        "",
        classification.raw_output.strip(),
        "",
        "--- Final Synthesis (Agent 3) ---",
        final_report.strip(),
        "",
        "=" * 60,
    ]
    return "\n".join(lines)


def format_tool_usage_report(tool_history: dict[str, list[str]]) -> str:
    """Format ordered tool usage per agent."""
    lines = [
        "",
        "=" * 60,
        "TOOL USAGE REPORT",
        "=" * 60,
        "",
    ]
    for agent_name, tools in tool_history.items():
        lines.append(agent_name)
        if not tools:
            lines.append("  (no tools recorded)")
        else:
            for i, tool in enumerate(tools, start=1):
                lines.append(f"  {i}. {tool}")
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)


def build_pipeline_context(
    url: str,
    extraction: ExtractionResult,
    classification: ClassificationResult | None = None,
) -> dict[str, Any]:
    """Structured context passed between agents."""
    ctx: dict[str, Any] = {
        "url": url,
        "extraction": extraction,
    }
    if classification is not None:
        ctx["classification"] = classification
    return ctx
