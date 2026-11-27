"""ChromaDB vector store wrapper."""
import chromadb


class VectorStore:
    def __init__(self, path: str, collection: str = "research_papers"):
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.col.count()

    def add_chunks(self, chunks: list[dict], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.col.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            embeddings=embeddings,
        )

    def delete_paper(self, paper_id: str) -> None:
        if self.col.count() > 0:
            self.col.delete(where={"paper_id": paper_id})

    def query(self, query_embedding: list[float], k: int = 8,
              paper_ids: list[str] | None = None) -> list[dict]:
        total = self.col.count()
        if total == 0:
            return []
        where = None
        if paper_ids:
            where = ({"paper_id": {"$in": paper_ids}} if len(paper_ids) > 1
                     else {"paper_id": paper_ids[0]})
        res = self.col.query(
            query_embeddings=[query_embedding],
            n_results=min(k, total),
            where=where,
        )
        hits = []
        for i, cid in enumerate(res["ids"][0]):
            hits.append({
                "id": cid,
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "distance": res["distances"][0][i],
            })
        return hits
