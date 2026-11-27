# Scientific Research Paper Comparison System (Multi-Query RAG + Cross-Encoder Reranking)

A research assistant that answers questions over a collection of scientific papers and compares papers on methods, datasets, metrics, results, limitations, and future work. Every answer cites the papers and pages it came from.

## Architecture

```
User question
     │
     ▼
LLM generates alternative queries (multi_query.py)
     │
     ▼
Each query searches the ChromaDB vector store (vector_store.py)
     │
     ▼
Results are merged and duplicate chunks are removed (pipeline.py)
     │
     ▼
Cross-Encoder reranks chunks against the ORIGINAL question (reranker.py)
     │
     ▼
Top chunks are passed to the LLM with numbered citations (generator.py)
     │
     ▼
Answer + sources + retrieved passages shown in Streamlit (app.py)
```

Comparison mode runs the same retrieval separately for each selected paper, then asks the LLM for a structured comparison across seven aspects.

## Project structure

```
Scientific-Research-Paper-RAG/
├── data/
│   ├── papers/            # downloaded PDFs (git-ignored)
│   ├── processed/         # ChromaDB index (git-ignored)
│   ├── paper_ids.txt      # ACL Anthology IDs to download
│   └── metadata.csv       # created by download_papers.py
├── src/
│   ├── pdf_processor.py   # PDF text extraction, header/footer removal, sections
│   ├── chunking.py        # chunking with metadata on every chunk
│   ├── embeddings.py      # Sentence Transformers embeddings
│   ├── vector_store.py    # ChromaDB wrapper
│   ├── llm.py             # Gemini / OpenAI client
│   ├── multi_query.py     # LLM-generated alternative queries
│   ├── reranker.py        # Cross-Encoder reranking
│   ├── generator.py       # answer and comparison prompts
│   ├── pipeline.py        # end-to-end retrieval, answering, comparison
│   └── app.py             # Streamlit UI
├── scripts/
│   ├── download_papers.py # downloads PDFs and metadata from ACL Anthology
│   └── build_index.py     # extracts, chunks, embeds, and indexes the papers
├── evaluation/
│   ├── questions.json     # 15 evaluation questions
│   └── evaluation.py      # runs questions and writes a results CSV
├── tests/
│   └── test_chunking.py
├── .env.example
├── requirements.txt
└── .gitignore
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your API key
```

Edit `.env` and set `GEMINI_API_KEY` (or switch `LLM_PROVIDER` to `openai` and set `OPENAI_API_KEY`). Never commit `.env`.

## Step 1: Collect the dataset

1. Choose one research topic from the list in the project brief (for example, Machine Translation).
2. Browse https://aclanthology.org/ and copy at least 20 paper IDs related to that topic into `data/paper_ids.txt`, one per line. Pick papers from several different years. An ID looks like `N19-1423`.
3. Run:

```bash
python scripts/download_papers.py
```

This saves each PDF to `data/papers/` and writes `data/metadata.csv` with paper ID, title, authors, year, URL, and file name. Failed downloads are printed to the console; remove or fix those IDs and re-run.

## Step 2: Build the index

```bash
python scripts/build_index.py
```

This extracts text from every PDF, splits it into chunks (900 characters with 120 overlap by default), embeds the chunks, and stores them in ChromaDB. PDFs that yield too little text (for example, scanned images) are listed in `data/processed/failed.txt`. You can re-run this script safely; it replaces each paper's chunks rather than duplicating them.

To experiment with chunk size, change the defaults in `src/chunking.py` or the call in `scripts/build_index.py`, then re-run. Record your choice and reasoning in the evaluation report.

## Step 3: Run the application

```bash
streamlit run src/app.py
```

- **Ask a question**: answers a question using all papers, or only the papers you select in the sidebar. The UI shows the generated search queries, the answer, the sources, and the retrieved passages with their rerank scores.
- **Compare two papers**: select exactly two papers and ask a comparison question. The answer is organized into research objectives, methodologies, datasets, evaluation metrics, results, limitations, and future directions, with similarities and differences for each.

Example comparison question: *"Compare the approaches used in the selected papers for neural machine translation."*

## Step 4: Evaluation

```bash
python evaluation/evaluation.py
```

This runs all 15 questions in `evaluation/questions.json` and writes `evaluation/results.csv`. Open the CSV and fill in the manual columns:

- `expected_answer`: what a correct answer should contain
- `retrieval_relevant (Y/N)`: were the retrieved passages relevant?
- `answer_supported (Y/N)`: is every claim in the answer supported by the retrieved passages?
- `reference_correct (Y/N)`: do the cited papers and pages match the claims?
- `notes`: anything else

Use the table to write your evaluation report. Question 11 is a deliberate test: the system should say the papers do not contain the information.

## Running tests

```bash
python -m pytest tests/
```

## Models used

| Component | Model / tool |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| LLM | Gemini (default) or OpenAI, set in `.env` |

## Deliverables checklist

- [ ] GitHub repository link
- [ ] Working Streamlit application
- [ ] Dataset description and source links (`data/metadata.csv`)
- [ ] System architecture diagram (add an image of the diagram above, or draw one in draw.io)
- [ ] Complete source code
- [ ] This README with setup and execution steps
- [ ] Evaluation report (`evaluation/results.csv` plus your written analysis)
- [ ] Screenshots of the application (ask mode and compare mode)
- [ ] Short demonstration video

## Notes

- Do not commit API keys. `.env` and the downloaded PDFs are git-ignored.
- Do not upload the paper PDFs to GitHub unless their licenses permit redistribution. The download script lets anyone rebuild the dataset from the source links.
