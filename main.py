from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.agent import KnowledgeBaseAgent
from src.embeddings import (
    EMBEDDING_PROVIDER_ENV,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    LocalEmbedder,
    OpenAIEmbedder,
    _mock_embed,
)
from src.chunking import RecursiveChunker
from src.models import Document
from src.store import EmbeddingStore

SAMPLE_FILES = [
    "data/python_intro.txt",
    "data/vector_store_notes.md",
    "data/rag_system_design.md",
    "data/customer_support_playbook.txt",
    "data/chunking_experiment_report.md",
    "data/vi_retrieval_notes.md",
    "data/luat-tri-tue-nhan-tạo-2025.txt",
]


def _safe_console_text(text: str) -> str:
    """Best-effort display for terminals that cannot render Unicode paths."""
    encoding = sys.stdout.encoding or "utf-8"
    try:
        return text.encode(encoding, errors="replace").decode(encoding, errors="replace")
    except Exception:
        return text


def load_documents_from_files(file_paths: list[str]) -> list[Document]:
    """Load documents from file paths for the manual demo."""
    allowed_extensions = {".md", ".txt"}
    documents: list[Document] = []

    for raw_path in file_paths:
        path = Path(raw_path)

        if path.suffix.lower() not in allowed_extensions:
            print(f"Skipping unsupported file type: {path} (allowed: .md, .txt)")
            continue

        if not path.exists() or not path.is_file():
            print(f"Skipping missing file: {path}")
            continue

        content = path.read_text(encoding="utf-8")
        documents.append(
            Document(
                id=path.stem,
                content=content,
                metadata={"source": str(path), "extension": path.suffix.lower()},
            )
        )

    return documents


def chunk_documents_for_embedding(
    docs: list[Document], chunk_size: int = 3000, min_chunk_chars: int = 200
) -> list[Document]:
    """
    Split long documents into smaller chunks so embedding APIs do not exceed limits.
    """
    chunker = RecursiveChunker(chunk_size=chunk_size)
    out: list[Document] = []
    for doc in docs:
        content = doc.content.strip()
        if len(content) <= chunk_size:
            out.append(doc)
            continue

        parts = [p.strip() for p in chunker.chunk(content) if p and p.strip()]
        for i, part in enumerate(parts):
            if len(part) < min_chunk_chars:
                continue
            out.append(
                Document(
                    id=f"{doc.id}__chunk_{i}",
                    content=part,
                    metadata={**doc.metadata, "doc_id": doc.id, "chunk_index": i},
                )
            )
    return out


def demo_llm(prompt: str) -> str:
    """A simple mock LLM for manual RAG testing."""
    preview = prompt[:400].replace("\n", " ")
    return f"[DEMO LLM] Generated answer from prompt preview: {preview}..."


def run_manual_demo(question: str | None = None, sample_files: list[str] | None = None) -> int:
    files = sample_files or SAMPLE_FILES
    query = question or "Summarize the key information from the loaded files."

    print("=== Manual File Test ===")
    print("Accepted file types: .md, .txt")
    print("Input file list:")
    for file_path in files:
        print(f"  - {_safe_console_text(file_path)}")

    docs = load_documents_from_files(files)
    if not docs:
        print("\nNo valid input files were loaded.")
        print("Create files matching the sample paths above, then rerun:")
        print("  python3 main.py")
        return 1

    print(f"\nLoaded {len(docs)} documents")
    for doc in docs:
        print(f"  - {_safe_console_text(doc.id)}: {_safe_console_text(doc.metadata['source'])}")

    load_dotenv(override=False)
    provider = os.getenv(EMBEDDING_PROVIDER_ENV, "").strip().lower()
    if not provider and os.getenv("OPENAI_API_KEY"):
        provider = "openai"
    if not provider:
        provider = "mock"
    if provider == "local":
        try:
            embedder = LocalEmbedder(model_name=os.getenv("LOCAL_EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    elif provider == "openai":
        try:
            embedder = OpenAIEmbedder(model_name=os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    else:
        embedder = _mock_embed

    print(f"\nEmbedding backend: {getattr(embedder, '_backend_name', embedder.__class__.__name__)}")

    indexed_docs = chunk_documents_for_embedding(docs)
    store = EmbeddingStore(collection_name="manual_test_store", embedding_fn=embedder)
    store.add_documents(indexed_docs)

    print(f"\nIndexed {len(indexed_docs)} chunks from {len(docs)} source documents")
    print(f"Stored {store.get_collection_size()} records in EmbeddingStore")
    print("\n=== EmbeddingStore Search Test ===")
    print(f"Query: {_safe_console_text(query)}")
    search_results = store.search(query, top_k=3)
    for index, result in enumerate(search_results, start=1):
        source = result["metadata"].get("source")
        print(f"{index}. score={result['score']:.3f} source={_safe_console_text(str(source))}")
        preview = result["content"][:120].replace(chr(10), " ")
        print(f"   content preview: {_safe_console_text(preview)}...")

    print("\n=== KnowledgeBaseAgent Test ===")
    agent = KnowledgeBaseAgent(store=store, llm_fn=demo_llm)
    print(f"Question: {_safe_console_text(query)}")
    print("Agent answer:")
    print(_safe_console_text(agent.answer(query, top_k=3)))
    return 0


def main() -> int:
    question = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else None
    return run_manual_demo(question=question)


if __name__ == "__main__":
    raise SystemExit(main())
