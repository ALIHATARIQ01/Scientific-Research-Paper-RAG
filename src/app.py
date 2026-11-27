"""Streamlit interface: ask questions across papers, or compare two papers."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.embeddings import Embedder  # noqa: E402
from src.pipeline import RAGPipeline, unique_sources  # noqa: E402
from src.reranker import Reranker  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

META_PATH = ROOT / "data" / "metadata.csv"
CHROMA_PATH = ROOT / "data" / "processed" / "chroma"

st.set_page_config(page_title="Research Paper RAG", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline(VectorStore(str(CHROMA_PATH)), Embedder(), Reranker())


st.title("Scientific Research Paper Assistant")
st.caption("Multi-Query RAG with Cross-Encoder reranking")

if not META_PATH.exists():
    st.error("data/metadata.csv not found. Run scripts/download_papers.py and "
             "scripts/build_index.py first.")
    st.stop()

meta = pd.read_csv(META_PATH, dtype=str).fillna("")
titles = dict(zip(meta["paper_id"], meta["title"]))
pipeline = load_pipeline()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Ask a question", "Compare two papers"])
    top_k = st.slider("Passages sent to the LLM", min_value=3, max_value=10, value=6)
    st.caption(f"Indexed chunks: {pipeline.store.count()}")
    if mode == "Ask a question":
        selected = st.multiselect(
            "Restrict to papers (leave empty to use all)",
            options=list(titles), format_func=lambda p: titles[p][:90],
        )
    else:
        selected = st.multiselect(
            "Pick exactly two papers",
            options=list(titles), format_func=lambda p: titles[p][:90],
            max_selections=2,
        )

question = st.text_area(
    "Your question",
    placeholder="e.g. How have researchers improved the accuracy of machine translation systems?",
)
submit = st.button("Submit", type="primary")


def show_passages(chunks: list[dict]) -> None:
    with st.expander("Retrieved passages (after reranking)"):
        for i, c in enumerate(chunks, start=1):
            m = c["metadata"]
            st.markdown(f"**[{i}] {m['title']}** · page {m['page']} · "
                        f"score {c['rerank_score']:.2f}")
            st.text(c["text"][:800])


if submit:
    if not question.strip():
        st.warning("Please enter a question.")
    elif mode == "Compare two papers":
        if len(selected) != 2:
            st.warning("Select exactly two papers to compare.")
        else:
            with st.spinner("Retrieving and comparing..."):
                result = pipeline.compare(question, selected, per_paper_k=top_k)
            st.subheader("Comparison")
            st.markdown(result["answer"])
            st.subheader("Generated search queries (per paper)")
            for pid, qs in result["queries"].items():
                st.markdown(f"**{titles[pid]}**")
                for q in qs:
                    st.write(f"- {q}")
            st.subheader("Sources")
            for s in unique_sources(result["chunks"]):
                st.markdown(f"- {s['title']} ({s['year']}), page {s['page']}  \n  {s['url']}")
            show_passages(result["chunks"])
    else:
        with st.spinner("Generating queries, retrieving, and reranking..."):
            result = pipeline.ask(question, paper_ids=selected or None, top_k=top_k)
        st.subheader("Answer")
        st.markdown(result["answer"])
        st.subheader("Generated search queries")
        for q in result["queries"]:
            st.write(f"- {q}")
        st.caption(f"{result['num_candidates']} unique candidates were reranked.")
        st.subheader("Sources")
        for s in unique_sources(result["chunks"]):
            st.markdown(f"- {s['title']} ({s['year']}), page {s['page']}  \n  {s['url']}")
        show_passages(result["chunks"])
