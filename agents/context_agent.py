"""Agent 2: Classification Agent (topic, sentiment, impact)."""

from __future__ import annotations

from agents.base import build_react_executor, run_agent
from tools import AGENT2_TOOLS
from utils.agent_state import ClassificationResult, ExtractionResult, parse_classification_result
from utils.tracer import ToolUsageTracker

AGENT_NAME = "Agent 2: Classification Agent"

INSTRUCTIONS = """
You are the Classification Agent — stage 2 of a multi-agent news analysis pipeline.
You receive structured output from Agent 1 (summary, entities, key sentences).
You do NOT have the full article text; classify the key sentences provided.

You have one tool available:

  transformers_classify
    The first line of Action Input must be "task=<name>", then the text to classify on the following lines.
    Supported tasks:
      task=topic     → labels: politics, business, sports, technology, health, world news, …
      task=sentiment → overall POSITIVE/NEGATIVE with a confidence score
      task=impact    → impact dimensions: economic, political, social, environmental, security

Think about which of the three classification tasks are most relevant to this article.
You can call transformers_classify up to three times — once for each task you consider useful.
Reason explicitly: "I need topic classification because… I should also check sentiment because…"

Your Final Answer MUST use exactly this structure:

TOPIC: (top topic label from the classification result)
TOPIC_SCORE: (numeric confidence score)
SENTIMENT: (POSITIVE or NEGATIVE)
SENTIMENT_SCORE: (numeric confidence score)
IMPACT_LABEL: (highest-scoring impact dimension)
PRIMARY_IMPACT: (same value as IMPACT_LABEL)

Then add a narrative paragraph (3-5 sentences) explaining how the topic, sentiment,
and impact dimensions fit together and what they reveal about the article's significance.
"""


def run_context_agent(
    extraction: ExtractionResult,
    tool_tracker: ToolUsageTracker,
) -> ClassificationResult:
    ctx = build_react_executor(
        agent_name=AGENT_NAME,
        agent_instructions=INSTRUCTIONS,
        tool_tracker=tool_tracker,
        tools=AGENT2_TOOLS,
        max_iterations=8,
    )
    key_text = "\n".join(extraction.key_sentences)
    if not key_text.strip():
        key_text = extraction.article_summary or extraction.raw_output[:2000]

    question = (
        f"{extraction.to_prompt_block()}\n\n"
        f"Text to classify (key sentences from Agent 1):\n{key_text}"
    )
    raw = run_agent(ctx, question)
    return parse_classification_result(raw)
