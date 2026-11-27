"""Split extracted paper text into overlapping chunks that carry paper metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_paper(
    extracted: dict,
    paper_meta: dict,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[dict]:
    """Chunk one paper page by page so every chunk keeps its page number and section.

    paper_meta should contain paper_id, title, authors, year and url (from metadata.csv).
    Each returned chunk: {"id": str, "text": str, "metadata": dict}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    paper_id = paper_meta["paper_id"]
    title = paper_meta.get("title") or extracted.get("title") or paper_id

    chunks = []
    for page in extracted["pages"]:
        for i, piece in enumerate(splitter.split_text(page["text"])):
            chunks.append({
                "id": f"{paper_id}::p{page['page']}::c{i}",
                "text": piece,
                "metadata": {
                    "paper_id": paper_id,
                    "title": str(title),
                    "authors": str(paper_meta.get("authors", "")),
                    "year": str(paper_meta.get("year", "")),
                    "url": str(paper_meta.get("url", "")),
                    "source_file": extracted["source_file"],
                    "page": int(page["page"]),
                    "section": str(page["section"]),
                },
            })
    return chunks
