"""Single ReAct agent for news intelligence analysis.

The LLM decides which tools to call and in what order. No pre-execution of tools.
"""

from __future__ import annotations

from agents.base import build_react_executor, run_agent
from tools import NLP_TOOLS
from utils.article_context import ArticleContext
from utils.tracer import ToolUsageTracker

AGENT_NAME = "News Intelligence Agent"

INSTRUCTIONS = """
You are a news intelligence analyst. You receive a news article and must produce a
comprehensive analysis report using the NLP tools at your disposal.

Available tools and how to use them:

  spacy_ner
    Input: the raw article text
    Returns: named entities grouped by type (PERSON, ORG, GPE, DATE, …)
    Use when you need to identify who, what organisations, and where are mentioned.

  transformers_classify
    Input: first line must be "task=<name>", followed by the text to classify.
    Supported tasks:
      task=topic     → labels: politics, business, sports, health, technology, …
      task=sentiment → overall POSITIVE/NEGATIVE with confidence score
      task=impact    → impact dimensions: economic, political, social, environmental, security
    You can call this tool up to three times (once per task) on the most relevant text.

  sentence_embed
    Input: several sentences separated by newlines (title on first line works well)
    Returns: a pairwise semantic similarity matrix — higher score = sentences are more related
    Use when you want to identify which sentences are most central to the story.

Decide for yourself which tools to use and in what order. You do not need to use all of them;
use your judgment about what helps you understand this specific article best.

Your Final Answer must be a markdown report with these sections:

## Summary
(3–5 sentence overview of what the article is about)

## Key Entities
(Bullet list of the most important people, organisations, and places)

## Classification
(Topic, sentiment, and the primary impact dimension with brief justification)

## Key Events
(Bullet list of the main things that happened or were reported)

## Analysis
(Context, significance, and any notable framing or narrative choices)
"""


def run_news_agent(
    article: ArticleContext,
    tool_tracker: ToolUsageTracker,
) -> str:
    ctx = build_react_executor(
        agent_name=AGENT_NAME,
        agent_instructions=INSTRUCTIONS,
        tool_tracker=tool_tracker,
        tools=NLP_TOOLS,
        max_iterations=12,
    )
    return run_agent(ctx, article.prompt_block())
