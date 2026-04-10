from __future__ import annotations

import uuid
from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


def _chroma_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma accepts str, int, float, bool in metadata values."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _to_float_list(vec: Any) -> list[float]:
    if vec is None:
        return []
    if hasattr(vec, "tolist"):
        return [float(x) for x in vec.tolist()]
    return [float(x) for x in vec]


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._chroma_client = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            self._chroma_client = chromadb.Client()
            # Unique name avoids cross-test pollution when multiple EmbeddingStore instances share a process.
            unique_name = f"{collection_name}_{uuid.uuid4().hex}"
            self._collection = self._chroma_client.get_or_create_collection(name=unique_name)
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None
            self._chroma_client = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        embedding = self._embedding_fn(doc.content)
        metadata = {**doc.metadata, "doc_id": doc.id}
        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": metadata,
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        q_emb = self._embedding_fn(query)
        ranked: list[dict[str, Any]] = []
        for r in records:
            score = _dot(q_emb, r["embedding"])
            ranked.append(
                {
                    "content": r["content"],
                    "score": score,
                    "metadata": dict(r.get("metadata", {})),
                }
            )
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def _all_records(self) -> list[dict[str, Any]]:
        if self._use_chroma and self._collection is not None:
            data = self._collection.get(include=["embeddings", "documents", "metadatas"])
            ids = data.get("ids") or []
            raw_embs = data.get("embeddings")
            if raw_embs is None:
                embs_list: list[Any] = []
            else:
                embs_list = list(raw_embs) if not hasattr(raw_embs, "tolist") else raw_embs
                if hasattr(raw_embs, "shape") and len(getattr(raw_embs, "shape", [])) == 2:
                    embs_list = [raw_embs[i] for i in range(raw_embs.shape[0])]
                elif isinstance(raw_embs, list):
                    embs_list = raw_embs
                else:
                    embs_list = list(raw_embs) if raw_embs is not None else []
            docs = data.get("documents")
            if docs is None:
                docs_list: list[Any] = []
            else:
                docs_list = list(docs) if isinstance(docs, list) else [docs]
            metas_raw = data.get("metadatas")
            if metas_raw is None:
                metas_list: list[Any] = []
            else:
                metas_list = list(metas_raw) if isinstance(metas_raw, list) else [metas_raw]
            records: list[dict[str, Any]] = []
            for i, rid in enumerate(ids):
                emb_raw = embs_list[i] if i < len(embs_list) else []
                records.append(
                    {
                        "id": rid,
                        "content": docs_list[i] if i < len(docs_list) else "",
                        "embedding": _to_float_list(emb_raw),
                        "metadata": dict(metas_list[i]) if i < len(metas_list) and metas_list[i] else {},
                    }
                )
            return records
        return list(self._store)

    def add_documents(self, docs: list[Document]) -> None:
        for doc in docs:
            rec = self._make_record(doc)
            if self._use_chroma and self._collection is not None:
                storage_id = f"{self._collection_name}_{self._next_index}_{uuid.uuid4().hex[:12]}"
                self._next_index += 1
                self._collection.add(
                    ids=[storage_id],
                    embeddings=[rec["embedding"]],
                    documents=[rec["content"]],
                    metadatas=[_chroma_metadata(rec["metadata"])],
                )
            else:
                self._store.append(rec)
                self._next_index += 1

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        records = self._all_records()
        return self._search_records(query, records, top_k)

    def get_collection_size(self) -> int:
        if self._use_chroma and self._collection is not None:
            return int(self._collection.count())
        return len(self._store)

    def search_with_filter(
        self, query: str, top_k: int = 3, metadata_filter: dict | None = None
    ) -> list[dict]:
        records = self._all_records()
        if metadata_filter:
            filtered = []
            for r in records:
                m = r.get("metadata", {})
                if all(m.get(k) == v for k, v in metadata_filter.items()):
                    filtered.append(r)
            records = filtered
        return self._search_records(query, records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        if self._use_chroma and self._collection is not None:
            try:
                got = self._collection.get(where={"doc_id": doc_id}, include=[])
                ids = got.get("ids") or []
                if not ids:
                    return False
                self._collection.delete(ids=ids)
                return True
            except Exception:
                got = self._collection.get(include=["metadatas"])
                metas = got.get("metadatas") or []
                ids_list = got.get("ids") or []
                to_del = [ids_list[i] for i, m in enumerate(metas) if m and m.get("doc_id") == doc_id]
                if not to_del:
                    return False
                self._collection.delete(ids=to_del)
                return True

        before = len(self._store)
        self._store = [r for r in self._store if r.get("metadata", {}).get("doc_id") != doc_id]
        return len(self._store) < before
