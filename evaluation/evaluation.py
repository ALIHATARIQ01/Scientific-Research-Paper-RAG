"""Run the evaluation questions through the pipeline and write results for manual scoring."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import Embedder  # noqa: E402
from src.pipeline import RAGPipeline  # noqa: E402
from src.reranker import Reranker  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

QUESTIONS = ROOT / "evaluation" / "questions.json"
RESULTS = ROOT / "evaluation" / "results.csv"
FIELDS = [
    "id", "type", "question", "generated_queries", "retrieved_sources", "answer",
    "expected_answer", "retrieval_relevant (Y/N)", "answer_supported (Y/N)",
    "reference_correct (Y/N)", "notes",
]


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    pipeline = RAGPipeline(
        VectorStore(str(ROOT / "data" / "processed" / "chroma")),
        Embedder(),
        Reranker(),
    )

    rows = []
    for item in questions:
        print(f"[{item['id']}/{len(questions)}] {item['question']}")
        result = pipeline.ask(item["question"])
        sources = "; ".join(
            f"{c['metadata']['title']} p.{c['metadata']['page']}" for c in result["chunks"]
        )
        rows.append({
            "id": item["id"],
            "type": item.get("type", ""),
            "question": item["question"],
            "generated_queries": " | ".join(result["queries"]),
            "retrieved_sources": sources,
            "answer": result["answer"],
            "expected_answer": "",
            "retrieval_relevant (Y/N)": "",
            "answer_supported (Y/N)": "",
            "reference_correct (Y/N)": "",
            "notes": "",
        })

    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} results to {RESULTS}. Fill in the manual columns and "
          "use them in your evaluation report.")


if __name__ == "__main__":
    main()
