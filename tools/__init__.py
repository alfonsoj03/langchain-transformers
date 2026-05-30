from tools.article_extractor import extract_article
from tools.spacy_tool import spacy_ner
from tools.transformers_tool import transformers_classify
from tools.sentence_tool import sentence_embed

# All tools including the HTTP extractor
SHARED_TOOLS = [
    extract_article,
    spacy_ner,
    transformers_classify,
    sentence_embed,
]

# NLP-only tools (no HTTP fetch); used by agents that receive article text directly
NLP_TOOLS = [spacy_ner, transformers_classify, sentence_embed]

# Legacy per-agent tool lists kept for backwards compatibility
AGENT1_TOOLS = [spacy_ner]
AGENT2_TOOLS = [transformers_classify]
AGENT3_TOOLS = [sentence_embed]

__all__ = [
    "SHARED_TOOLS",
    "NLP_TOOLS",
    "AGENT1_TOOLS",
    "AGENT2_TOOLS",
    "AGENT3_TOOLS",
    "extract_article",
    "spacy_ner",
    "transformers_classify",
    "sentence_embed",
]
