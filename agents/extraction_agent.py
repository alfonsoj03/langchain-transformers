"""Agent 1: Extraction & Entity Agent."""

from __future__ import annotations

from agents.base import build_react_executor, run_agent
from tools import AGENT1_TOOLS
from utils.agent_state import ExtractionResult, parse_extraction_result
from utils.article_context import ArticleContext
from utils.tracer import ToolUsageTracker

AGENT_NAME = "Agent 1: Extraction & Entity Agent"

INSTRUCTIONS = """
You are the Extraction & Entity Agent — stage 1 of a multi-agent news analysis pipeline.
Your output feeds directly into Agents 2 and 3, so accuracy matters.

You have one tool available:

  spacy_ner
    Input: the raw article text
    Returns: named entities grouped by type (PERSON, ORG, GPE, DATE, …),
             entity count, and representative noun phrases

Think: what do you need from the article to identify entities and key facts?
Then call spacy_ner with the full article text as the Action Input.

Your Final Answer MUST use exactly this structure (plain labels, no markdown headers):

ARTICLE_SUMMARY:
(3-5 sentence summary of what the article is about)

MAIN_EVENTS:
- first main event or development
- second main event
(add as many as needed, at least 3)

ENTITIES_JSON:
(paste the complete JSON object from the spacy_ner observation)

KEY_SENTENCES:
1. Most informative sentence from the article (verbatim or lightly trimmed)
2. Second key sentence
3. Third key sentence
(add up to 5 sentences)
"""


def run_extraction_agent(
    article: ArticleContext,
    tool_tracker: ToolUsageTracker,
) -> ExtractionResult:
    ctx = build_react_executor(
        agent_name=AGENT_NAME,
        agent_instructions=INSTRUCTIONS,
        tool_tracker=tool_tracker,
        tools=AGENT1_TOOLS,
        max_iterations=6,
    )
    question = (
        f"Extract entities and key sentences from this article.\n\n"
        f"{article.prompt_block()}"
    )
    raw = run_agent(ctx, question)
    return parse_extraction_result(raw, title=article.title, url=article.url)
