"""End-to-end pipeline: multi-query retrieval -> dedupe -> Cross-Encoder rerank -> LLM answer."""
from src.generator import answer_question, compare_papers
from src.multi_query import generate_queries


class RAGPipeline:
    def __init__(self, store, embedder, reranker):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, question: str, paper_ids: list[str] | None = None,
                 n_queries: int = 4, per_query: int = 8, top_k: int = 6) -> dict:
        # 1. One question -> several queries (the original question is always included)
        queries = generate_queries(question, n=n_queries)

        # 2. Search the vector store with each query and merge, keeping one copy per chunk
        pool: dict[str, dict] = {}
        for q in queries:
            query_vec = self.embedder.embed([q])[0]
            for hit in self.store.query(query_vec, k=per_query, paper_ids=paper_ids):
                existing = pool.get(hit["id"])
                if existing is None or hit["distance"] < existing["distance"]:
                    pool[hit["id"]] = hit
        candidates = list(pool.values())

        # 3. Rerank all unique candidates against the ORIGINAL question
        top = self.reranker.rerank(question, candidates, top_k=top_k)
        return {"queries": queries, "num_candidates": len(candidates), "chunks": top}

    def ask(self, question: str, paper_ids: list[str] | None = None, top_k: int = 6) -> dict:
        result = self.retrieve(question, paper_ids=paper_ids, top_k=top_k)
        if not result["chunks"]:
            result["answer"] = "No relevant passages were found in the indexed papers."
            return result
        try:
            result["answer"] = answer_question(question, result["chunks"])
        except Exception as exc:
            result["answer"] = (
                f"The LLM could not generate an answer right now ({exc.__class__.__name__}). "
                "The retrieved passages below are still valid. Try again in a minute."
            )
        return result

    def compare(self, question: str, paper_ids: list[str], per_paper_k: int = 5) -> dict:
        if len(paper_ids) != 2:
            raise ValueError("Comparison requires exactly two papers.")

        # Retrieve separately for each paper so both get fair representation
        chunks, queries_by_paper, titles = [], {}, []
        for pid in paper_ids:
            result = self.retrieve(question, paper_ids=[pid], top_k=per_paper_k)
            queries_by_paper[pid] = result["queries"]
            chunks.extend(result["chunks"])
            if result["chunks"]:
                titles.append(result["chunks"][0]["metadata"]["title"])
            else:
                titles.append(pid)

        if not chunks:
            return {"answer": "No relevant passages were found for these papers.",
                    "queries": queries_by_paper, "chunks": []}

        answer = compare_papers(question, chunks, titles)
        return {"answer": answer, "queries": queries_by_paper, "chunks": chunks}


def unique_sources(chunks: list[dict]) -> list[dict]:
    """Deduplicate (title, page) pairs for display in the source list."""
    seen, sources = set(), []
    for c in chunks:
        m = c["metadata"]
        key = (m["title"], m["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"title": m["title"], "year": m["year"],
                            "page": m["page"], "url": m["url"]})
    return sources
