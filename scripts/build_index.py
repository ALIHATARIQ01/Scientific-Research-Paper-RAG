"""Extract, chunk, embed and index every paper listed in data/metadata.csv."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_paper  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.pdf_processor import extract_paper  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

META_FILE = ROOT / "data" / "metadata.csv"
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    meta = pd.read_csv(META_FILE, dtype=str).fillna("")
    PROCESSED.mkdir(parents=True, exist_ok=True)

    store = VectorStore(str(PROCESSED / "chroma"))
    embedder = Embedder()
    failed = []

    for _, row in meta.iterrows():
        paper = row.to_dict()
        pdf_path = ROOT / "data" / "papers" / paper["file"]
        if not pdf_path.exists():
            failed.append(f"{paper['paper_id']}\tPDF missing")
            continue
        try:
            extracted = extract_paper(pdf_path)
            if not extracted["ok"]:
                failed.append(f"{paper['paper_id']}\t{extracted['error']}")
                continue

            store.delete_paper(paper["paper_id"])  # makes re-runs idempotent
            chunks = chunk_paper(extracted, paper)
            store.add_chunks(chunks, embedder.embed([c["text"] for c in chunks]))
            print(f"indexed {paper['paper_id']}: {len(chunks)} chunks from "
                  f"{extracted['num_pages']} pages")
        except Exception as exc:
            failed.append(f"{paper['paper_id']}\t{exc}")

    (PROCESSED / "failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""),
                                          encoding="utf-8")
    print(f"\nTotal chunks in index: {store.count()}")
    if failed:
        print(f"{len(failed)} paper(s) failed; see {PROCESSED / 'failed.txt'}")


if __name__ == "__main__":
    main()
