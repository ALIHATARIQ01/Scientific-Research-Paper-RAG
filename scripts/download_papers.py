"""Download PDFs and metadata from the ACL Anthology for the IDs in data/paper_ids.txt."""
import csv
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PAPERS_DIR = ROOT / "data" / "papers"
IDS_FILE = ROOT / "data" / "paper_ids.txt"
META_FILE = ROOT / "data" / "metadata.csv"
HEADERS = {"User-Agent": "research-paper-rag-student-project/1.0"}
FIELDS = ["paper_id", "title", "authors", "year", "url", "file"]


def parse_bib(text: str) -> dict:
    """Extract title, authors and year from a BibTeX entry.
    Handles values wrapped in {braces} or "quotes"."""
    def get(field: str) -> str:
        m = re.search(rf"^\s*{field}\s*=\s*", text, re.MULTILINE | re.IGNORECASE)
        if not m:
            return ""
        rest = text[m.end():]
        if rest.startswith("{"):
            depth, end = 0, None
            for i, ch in enumerate(rest):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            value = rest[1:end] if end is not None else ""
        elif rest.startswith('"'):
            end = rest.find('"', 1)
            value = rest[1:end] if end != -1 else ""
        else:
            value = rest.split(",")[0].split("\n")[0]
        return re.sub(r"[{}]", "", value).strip()

    return {
        "title": " ".join(get("title").split()),
        "authors": " ".join(get("author").split()).replace(" and ", "; "),
        "year": get("year"),
    }


def main() -> None:
    ids = [
        line.strip() for line in IDS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if len(ids) < 20:
        print(f"Warning: only {len(ids)} IDs listed; the project requires at least 20.")

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in ids:
        base = f"https://aclanthology.org/{pid}"
        try:
            bib = requests.get(base + ".bib", headers=HEADERS, timeout=30)
            bib.raise_for_status()
            info = parse_bib(bib.text)

            pdf = requests.get(base + ".pdf", headers=HEADERS, timeout=60)
            pdf.raise_for_status()
            filename = f"{pid}.pdf"
            (PAPERS_DIR / filename).write_bytes(pdf.content)

            rows.append({"paper_id": pid, "title": info["title"], "authors": info["authors"],
                         "year": info["year"], "url": base, "file": filename})
            print(f"ok      {pid}  {info['title'][:70]}")
        except Exception as exc:  # keep going if one paper fails
            print(f"FAILED  {pid}  {exc}")
        time.sleep(1)  # be polite to the server

    with META_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDownloaded {len(rows)} of {len(ids)} papers. Metadata written to {META_FILE}")
    if len(rows) < 20:
        sys.exit("Fewer than 20 papers downloaded. Add more IDs and re-run.")


if __name__ == "__main__":
    main()
