"""Answer generation and structured paper comparison, grounded in numbered excerpts."""
from src.llm import generate

ANSWER_PROMPT = """You answer questions using only the numbered excerpts from research papers below.

Rules:
- Use only information in the excerpts. If they do not contain enough information, say so clearly.
- Cite sources inline with their numbers, for example [1] or [2][3].
- Name the paper when you state a finding.
- Do not invent results, datasets, or metrics.

Excerpts:
{context}

Question: {question}

Answer:"""

COMPARE_PROMPT = """You are comparing research papers using only the numbered excerpts below.

Papers being compared:
{papers}

Write a structured comparison in Markdown with these sections, in this order:
1. Research objectives
2. Methodologies and models
3. Datasets used
4. Evaluation metrics
5. Experimental results
6. Limitations
7. Future research directions

For each section, state what each paper does, then list the similarities and differences.
If the excerpts do not cover a section for a paper, write "Not stated in retrieved excerpts" for that paper.
Cite excerpts inline with their numbers, for example [1]. Do not use information outside the excerpts.

Excerpts:
{context}

Comparison question: {question}"""


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        m = c["metadata"]
        header = (f"[{i}] {m.get('title')} ({m.get('year')}), "
                  f"page {m.get('page')}, section: {m.get('section')}")
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n".join(blocks)


def answer_question(question: str, chunks: list[dict]) -> str:
    return generate(ANSWER_PROMPT.format(context=format_context(chunks), question=question))


def compare_papers(question: str, chunks: list[dict], paper_titles: list[str]) -> str:
    papers = "\n".join(f"- {t}" for t in paper_titles)
    return generate(COMPARE_PROMPT.format(
        papers=papers, context=format_context(chunks), question=question
    ))
