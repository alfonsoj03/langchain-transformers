# Run failure analysis (terminal output)

Summary of what went wrong in the `python main.py` run documented in the terminal log (Agents 1–3), why `_Exception` appears in the tool report, and recommended fixes.

---

## Executive summary

| Area | Status |
|------|--------|
| Article pre-extract | **OK** — 454 words fetched |
| Agent 1 (Extraction) | **Failed** — hit iteration limit; no usable Final Answer |
| Agent 2 (Context) | **Partial** — one real tool path; mostly LLM text without tools |
| Agent 3 (Impact) | **Failed** — iteration limit; impact tool never ran correctly |
| `_Exception` in tool report | **Not a real tool** — ReAct parse failures |

The pipeline **does run end-to-end**, but the **ReAct loop + Cursor Cloud Agent LLM** combination is unreliable: the model often ignores the required `Action:` / `Action Input:` format, burns steps on parse errors, and passes wrong tool names or placeholder text into tools.

---

## What `_Exception` means

`_Exception` is **not** a tool you registered. It is injected by LangChain’s `AgentExecutor` when `handle_parsing_errors=True` (see `agents/base.py`) and the **ReAct output parser** cannot read the model’s reply.

Typical observation:

```text
Action: _Exception
Observation: Invalid or incomplete response
```

That means the Cursor agent returned text that **does not match** the strict pattern:

```text
Thought: ...
Action: <exact_tool_name>
Action Input: <single string input>
```

Common parser-breaking patterns seen in your run:

- Markdown: `**Action:** spacy_ner` instead of `Action: spacy_ner`
- Invalid action line: `Action: ** spacy_ner` (spaces/markdown)
- **Multiple** Thought/Action/Final Answer blocks in **one** LLM response
- `Final Answer:` plus `Action:` in the same message (parser rejects this)
- Missing `Action Input:` after `Action:`

Each failed parse consumes an iteration and shows up in the tool report as `_Exception`.

---

## Issue 1 — Cursor Cloud Agent is a poor fit for ReAct

**Symptom:** Long, essay-style replies; simulated tool results inside the answer; repeated retries.

**Cause:** `ChatCursor` (`agents/cursor_llm.py`) calls **POST `/v1/agents`** — a **coding cloud agent**, not a chat completion API tuned for a single-line ReAct step. That agent:

- Is optimized for multi-step coding workflows (often Max Mode on cloud).
- Does not reliably emit one `Action` + one `Action Input` per turn.
- Sometimes “hallucinates” tool JSON in the narrative instead of calling tools via LangChain.

**Evidence from your log:** Agent 1 prints full NER/topic/embedding **results in markdown** before LangChain ever invokes `spacy_ner` correctly; later steps retry with broken `Action:` lines.

**Fixes (pick one direction):**

1. **Best for this project:** Stop using Cloud Agents API for each ReAct step. Use a **chat/completions-style** backend (or `cursor-sdk` **local** `Agent` only if you accept IDE-side runs) with a model that follows instructions per turn.
2. **If you keep Cloud Agents:** Replace ReAct with a **fixed pipeline** (call `spacy_ner` → `transformers_classify` → `sentence_embed` in Python without an LLM loop) and use the LLM only once for the final narrative report.
3. **Hybrid:** One LLM call returns structured JSON (`tools_to_run`, `article_excerpt`); Python executes tools deterministically.

---

## Issue 2 — Wrong or invalid tool names

**Symptom:**

```text
** spacy_ner ** is not a valid tool, try one of [spacy_ner, transformers_classify, sentence_embed].
```

**Cause:** Registered tool names are **snake_case** (`spacy_ner`, `transformers_classify`, `sentence_embed`). The model used display-style names or markdown (`spaCy`, `Transformers`, `** spacy_ner **`).

**Note:** The tool report shows `spaCy` / `Transformers` because `utils/tracer.py` **renames** tools for display (`spacy_ner` → `spaCy`). That can confuse the model if it reads prior logs.

**Fixes:**

- Strengthen the prompt: *“Action must be exactly one of: spacy_ner, transformers_classify, sentence_embed — no markdown, no spaces.”*
- Add **aliases** via thin wrapper tools (e.g. register `spaCy` as a second name pointing to the same function) — only if you keep ReAct.
- In the tracer, log **raw** `action.tool` names in the report (or show both raw + display).

---

## Issue 3 — Bad tool inputs (placeholders, not article text)

**Symptom (first spaCy call):**

```json
{"entities": {}, "entity_count": 0, "token_count": 9, "sentence_count": 1}
```

**Cause:** `Action Input` was a **placeholder** (e.g. `[full article text from prompt]`) or a tiny fragment, not the 454-word article.

**Fixes:**

- In `utils/article_context.py`, expose a dedicated **`article.text_for_tools`** (plain string) and instruct agents: *“Copy the block labeled ARTICLE_BODY verbatim into Action Input.”*
- **Pre-bind tools in code:** e.g. `spacy_ner(article.body)` without asking the LLM to paste the full text.
- Truncate to a safe max length in the tool wrapper (already partially done in tools) but ensure the **full** excerpt is passed from code, not from the LLM.

---

## Issue 4 — `transformers_classify` always returns `sentiment` (Agent 3)

**Symptom:** Agent 3 asked for `task: impact` but observations show:

```json
{"task": "sentiment", "overall": {"label": "POSITIVE", ...}}
```

**Cause:** ReAct passes **one string** as `Action Input`. LangChain binds it to the **first** parameter `text` only; `task` defaults to **`"sentiment"`** in `tools/transformers_tool.py`.

So inputs like `{"text": "...", "task": "impact"}` or prose with “task impact” do **not** set `task` unless you parse them.

**Fixes:**

- Change the tool to accept a **single** string and parse internally, e.g.:
  - First line: `task=impact`
  - Rest: article text  
  - Or JSON: `{"task":"impact","text":"..."}`
- Or use **StructuredTool** with a Pydantic schema (`text`, `task`).
- For Agent 3, call `transformers_classify(article.summary, task="impact")` from Python and skip LLM tool routing for that step.

---

## Issue 5 — Iteration and time limits

**Symptom:**

```text
Final Result: Agent stopped due to iteration limit or time limit.
```

**Cause:** Each `_Exception` and invalid tool name **counts as an iteration**. Agent 1 had `max_iterations=10` but used several steps on parse errors and duplicate “final answers” inside one model response.

**Fixes:**

- Fix Issues 1–4 first (fewer wasted steps).
- Raise `max_iterations` only as a **temporary** measure (e.g. 15) — does not fix root cause.
- Set `early_stopping_method="generate"` and/or lower `max_execution_time` only after the LLM behaves.
- Consider `max_iterations=3` **hard cap** in the prompt **plus** enforcement in code (stop executor after 3 real tool calls).

---

## Issue 6 — Agent 1 stopped before a valid Final Answer

**Symptom:** Report shows `Agent stopped due to iteration limit` for Agent 1; Agent 2’s caveat says *“Agent 1 provided no prior extraction.”*

**Cause:** Combination of parse failures, invalid tool names, and the model emitting a complete **Final Answer** in free form without a parseable `Final Answer:` line — so the executor never finishes cleanly.

**Fixes:**

- Same as Issues 1–5.
- Optionally: if tools have run successfully twice, **force** `AgentFinish` in a custom callback (advanced).

---

## Issue 7 — Display vs. reality in the tool report

**Symptom:** Report lists `spaCy`, `Transformers`, `** spacy_ner`, `_Exception` as if they were tools.

**Cause:**

| Log label | What actually happened |
|-----------|-------------------------|
| `spaCy` | Real call to `spacy_ner` (display rename) |
| `Transformers` | Real call to `transformers_classify` |
| `** spacy_ner` | Invalid action string (tool not invoked) |
| `_Exception` | Parse error (tool not invoked) |

**Fix:** Update `ToolUsageTracker` to record only **successful** tool runs, or separate “parse errors” from “tools used.”

---

## Issue 8 — Cloud Agents cost, latency, and Max Mode

**Symptom:** Very slow steps; expensive runs; “Max Mode” in Cursor UI.

**Cause:** Each ReAct step = **create/poll a cloud agent run**. [Cloud Agents docs](https://cursor.com/docs/cloud-agent) state cloud agents use **Max Mode** with no API toggle. `composer-2.5` only supports `fast=true|false` via `GET /v1/models` — not a separate “reasoning” param.

**Fixes:**

- Use **`fast: false`** (Standard tier) — already intended via `CURSOR_MODEL_FAST=false`.
- For lower cost/latency: move LLM off Cloud Agents API (see Issue 1).
- Do not expect `CURSOR_MODEL_REASONING=low` to affect `composer-2.5` on the cloud API until Cursor exposes that parameter for that model.

---

## Recommended fix priority

### Quick wins (low effort)

1. Parse `transformers_classify` input for `task=` / JSON in the action string.
2. Pass `article.body` into tools from Python for at least the first NER + topic calls.
3. Tighten ReAct prompt: exact tool names, no markdown, one action per message.
4. Fix tool report to distinguish `_Exception` / invalid actions from real tools.

### Medium effort

5. Markdown-tolerant **custom output parser** (or regex fallback) for Cursor’s `**Action:**` style.
6. Tool name aliases matching common LLM mistakes.

### Structural (most reliable)

7. **Replace ReAct loop** with deterministic tool pipeline + single LLM synthesis step.
8. **Replace Cloud Agents API** with a chat-style model endpoint for agent steps.

---

## Minimal “get a clean run” checklist

- [ ] LLM backend emits strict `Action:` / `Action Input:` (or stop using ReAct).
- [ ] Tool inputs use real `article` text from code, not placeholders.
- [ ] `transformers_classify` receives `task=topic|sentiment|impact` explicitly.
- [ ] `max_iterations` not consumed by `_Exception` retries.
- [ ] Tracer/report does not treat `_Exception` as a user-facing “tool.”

---

## Files involved

| File | Role |
|------|------|
| `agents/base.py` | ReAct template, `handle_parsing_errors=True`, executor limits |
| `agents/cursor_llm.py` | Cloud Agents API per LLM call |
| `agents/extraction_agent.py` | Agent 1 instructions and tools |
| `agents/context_agent.py` | Agent 2 |
| `agents/impact_agent.py` | Agent 3 (`task: impact`) |
| `tools/transformers_tool.py` | `task` defaults to `sentiment` |
| `utils/tracer.py` | Display names; logs failed parses as tool names |

---

*Generated from analysis of the terminal run where Agent 1/3 hit iteration limits and multiple `_Exception` observations appeared.*
