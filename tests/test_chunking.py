"""Unit tests for chunking. Run from the project root with: python -m pytest tests/"""
from src.chunking import chunk_paper


def test_chunks_keep_metadata_and_respect_size_limit():
    extracted = {
        "source_file": "paper.pdf",
        "title": "Extracted Title",
        "pages": [{"page": 1, "section": "Introduction", "text": "word " * 800}],
    }
    paper_meta = {"paper_id": "X19-1", "title": "A Test Paper", "authors": "Doe, Jane",
                  "year": "2019", "url": "https://aclanthology.org/X19-1"}

    chunks = chunk_paper(extracted, paper_meta, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(len(c["text"]) <= 300 for c in chunks)
    for c in chunks:
        assert c["metadata"]["paper_id"] == "X19-1"
        assert c["metadata"]["title"] == "A Test Paper"
        assert c["metadata"]["page"] == 1
        assert c["metadata"]["section"] == "Introduction"
    assert len({c["id"] for c in chunks}) == len(chunks)
