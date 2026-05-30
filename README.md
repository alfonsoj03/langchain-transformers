# News Intelligence Analyzer

Multi-agent news analysis system using **LangChain** (ReAct agents), the **Cursor Cloud Agents API** (Composer 2.5), and NLP tools (spaCy, Transformers, Sentence Transformers).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
# Edit .env and set CURSOR_API_KEY (from https://cursor.com/dashboard/api)
```

## Usage

```bash
python main.py "https://example-news-site.com/article"
```

Or run interactively:

```bash
python main.py
```

## Architecture

The article is **fetched once** before agents run. Three ReAct agents each own **one non-overlapping tool** and pass **structured output** downstream (no full article body after stage 1):

1. **Extraction & Entity Agent** – `spacy_ner` on full article → entities, key sentences  
2. **Classification Agent** – `transformers_classify` (topic, sentiment, impact) on key sentences only  
3. **Impact & Report Agent** – `sentence_embed` + synthesis → final markdown report  

Each agent uses at most **3 tool calls**, then a structured Final Answer. Console output includes Thought / Action / Observation traces and a tool usage summary.

## Troubleshooting

### `Storage mode is disabled` (HTTP 403)

The Cloud Agents API needs **Privacy Mode** (with storage), not **Privacy Mode (Legacy)** or Ghost / no-storage mode.

1. Open [cursor.com/settings](https://cursor.com/settings) (or **Cursor → Settings → General**, `Cmd+Shift+J` on Mac).
2. Change privacy from **Privacy Mode (Legacy)** to **Privacy Mode**.
3. If **Ghost mode** / **Local mode** is on (**Settings → Advanced**), turn it off.
4. On a team plan, a team admin may need to update **Dashboard → Settings → Privacy**.
5. Restart the Cursor desktop app, then run `python main.py` again.

Legacy privacy blocks *all* server-side storage, so cloud agents cannot be created via API. Standard Privacy Mode still keeps zero data retention with model providers; Cursor only stores what cloud agents need (session state, runs, optional memories). See [Cursor data use](https://cursor.com/data-use).
