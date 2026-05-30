#!/usr/bin/env python3
"""News Intelligence Analyzer — multi-agent ReAct pipeline."""

from __future__ import annotations

import sys

from dotenv import load_dotenv

from agents.context_agent import run_context_agent
from agents.extraction_agent import run_extraction_agent
from agents.impact_agent import run_impact_agent
from utils.article_context import pre_extract_article
from utils.report import format_analysis_report, format_tool_usage_report
from utils.tracer import ToolUsageTracker

load_dotenv()


def _get_url_from_args() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1].strip()
    url = input("Enter news article URL: ").strip()
    if not url:
        print("Error: URL is required.", file=sys.stderr)
        sys.exit(1)
    return url


def main() -> None:
    url = _get_url_from_args()
    if not url.startswith(("http://", "https://")):
        print("Error: URL must start with http:// or https://", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 60)
    print("NEWS INTELLIGENCE ANALYZER")
    print("=" * 60)
    print(f"Input URL: {url}\n")

    tool_tracker = ToolUsageTracker()

    print("Fetching article (one-time HTTP fetch before agents run)...")
    try:
        article = pre_extract_article(url)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    tool_tracker.record("Pipeline", "extract_article")
    print(f"Fetched: {article.title} ({article.word_count} words)\n")

    # Each agent runs its own ReAct loop; the LLM decides which tools to call.
    extraction = run_extraction_agent(article, tool_tracker)
    classification = run_context_agent(extraction, tool_tracker)
    final_report = run_impact_agent(extraction, classification, tool_tracker)

    analysis_report = format_analysis_report(
        url=url,
        final_report=final_report,
        extraction=extraction,
        classification=classification,
    )
    tool_report = format_tool_usage_report(tool_tracker.get_history())

    print(analysis_report)
    print(tool_report)


if __name__ == "__main__":
    main()
