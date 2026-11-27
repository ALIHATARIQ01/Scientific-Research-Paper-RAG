"""Multi-query generation: one user question becomes several search queries."""
import json
import re

from src.llm import generate

PROMPT = """You help search a collection of scientific research papers.
Rewrite the user question as {n} different search queries that could retrieve relevant passages.
Vary the wording and focus (synonyms, technical terms, methods, datasets, evaluation).
Return only a JSON array of strings, with no other text.

Question: {question}"""


def generate_queries(question: str, n: int = 4) -> list[str]:
    """Return the original question plus up to n LLM-generated alternatives (deduplicated).

    If the LLM call fails, only the original question is returned, so retrieval still works.
    """
    generated: list[str] = []
    try:
        raw = generate(PROMPT.format(n=n, question=question))
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            generated = [q.strip() for q in parsed if isinstance(q, str) and q.strip()]
    except Exception:
        generated = []

    seen, queries = set(), []
    for q in [question] + generated[:n]:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            queries.append(q)
    return queries
