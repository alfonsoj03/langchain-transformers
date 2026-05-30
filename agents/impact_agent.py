"""Agent 3: Impact & Report Agent."""

from __future__ import annotations

from agents.base import build_react_executor, run_agent
from tools import AGENT3_TOOLS
from utils.agent_state import ClassificationResult, ExtractionResult
from utils.tracer import ToolUsageTracker

AGENT_NAME = "Agent 3: Impact & Report Agent"

INSTRUCTIONS = """
You are the Impact & Report Agent — the final stage of a multi-agent news analysis pipeline.
You receive structured outputs from Agent 1 (entities, events, key sentences) and Agent 2
(topic, sentiment, impact classification). You do NOT have the full article text.

You have one tool available:

  sentence_embed
    Input: several sentences separated by newlines (put the article title first)
    Returns: a pairwise semantic similarity matrix between those sentences
    Higher score = sentences share more meaning; useful for identifying which sentences
    are most central to the story and which are tangential.

Think: would semantic similarity between Agent 1's key sentences help you understand
the narrative structure or rank their importance? If yes, call sentence_embed.
If the key sentences are already clearly ranked or the article is short, you may skip it.

Your Final Answer MUST be a complete markdown analysis report with these sections:

## Article Summary
(Concise overview synthesising Agent 1 summary and Agent 2 classifications)

## Key Entities
(Bullet list of the most important people, organisations, and places from Agent 1)

## Context and Interpretation
(Topic, sentiment, and narrative framing — grounded in Agent 2 findings)

## Impact Assessment
(Impact dimensions and their implications, using Agent 2 scores and any embedding insights)

## Main Events
(Timeline or bullet list from Agent 1 main events)
"""


def run_impact_agent(
    extraction: ExtractionResult,
    classification: ClassificationResult,
    tool_tracker: ToolUsageTracker,
) -> str:
    ctx = build_react_executor(
        agent_name=AGENT_NAME,
        agent_instructions=INSTRUCTIONS,
        tool_tracker=tool_tracker,
        tools=AGENT3_TOOLS,
        max_iterations=6,
    )
    segments: list[str] = []
    if extraction.title:
        segments.append(extraction.title)
    segments.extend(extraction.key_sentences[:6])
    embed_candidates = "\n".join(segments)

    question = (
        f"Title: {extraction.title}\n"
        f"URL: {extraction.url}\n\n"
        f"{extraction.to_prompt_block()}\n\n"
        f"{classification.to_prompt_block()}\n\n"
        f"Sentences available for sentence_embed (title + key sentences):\n{embed_candidates}\n\n"
        "Write the final markdown analysis report."
    )
    return run_agent(ctx, question)
