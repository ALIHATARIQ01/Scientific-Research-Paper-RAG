"""PDF text extraction: removes running headers/footers, keeps page numbers and section headings."""
import re
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

KEYWORD_HEADING = re.compile(
    r"^(abstract|introduction|related work|background|method\w*|approach|experiments?|"
    r"results?|discussion|limitations?|conclusions?|future work|references|"
    r"acknowledg\w*|appendix)\s*$",
    re.IGNORECASE,
)
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s\-:,&]{2,60}$")
PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,4}(\s+of\s+\d{1,4})?$", re.IGNORECASE)


def is_heading(line: str) -> bool:
    return bool(KEYWORD_HEADING.match(line) or NUMBERED_HEADING.match(line))


def _page_lines(page) -> list[str]:
    return [ln.strip() for ln in page.get_text("text").splitlines() if ln.strip()]


def _guess_title(first_page_lines: list[str], fallback: str) -> str:
    for ln in first_page_lines[:15]:
        if len(ln) > 15 and not is_heading(ln) and not PAGE_NUMBER.match(ln):
            return ln
    return fallback


def extract_paper(path, min_chars: int = 500) -> dict:
    """Extract text from a PDF.

    Returns a dict with keys: source_file, title, num_pages, pages, ok, error.
    Each page entry has: page (1-based), section (last heading seen), text.
    ok is False when the PDF has too little extractable text (e.g. scanned images).
    """
    path = Path(path)
    doc = fitz.open(path)
    try:
        pages_lines = [_page_lines(p) for p in doc]
        n = len(pages_lines)
        meta_title = (doc.metadata or {}).get("title") or ""

        # Lines that repeat on at least half the pages are running headers/footers.
        counts = Counter(ln for lines in pages_lines for ln in set(lines))
        threshold = max(2, n // 2)
        repeated = {
            ln for ln, c in counts.items()
            if n >= 4 and c >= threshold and len(ln) < 120
        }

        pages, section, total = [], "Front matter", 0
        for idx, lines in enumerate(pages_lines, start=1):
            kept = []
            for ln in lines:
                if ln in repeated or PAGE_NUMBER.match(ln):
                    continue
                if is_heading(ln):
                    section = ln
                kept.append(ln)
            text = "\n".join(kept)
            total += len(text)
            if text:
                pages.append({"page": idx, "section": section, "text": text})

        first_lines = pages_lines[0] if pages_lines else []
        title = meta_title if len(meta_title) > 10 else _guess_title(first_lines, path.stem)
    finally:
        doc.close()

    ok = total >= min_chars
    return {
        "source_file": path.name,
        "title": title,
        "num_pages": n,
        "pages": pages if ok else [],
        "ok": ok,
        "error": None if ok else "too little extractable text (scanned or image-only PDF?)",
    }
