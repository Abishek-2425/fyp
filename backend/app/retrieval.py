"""Multilingual retrieval service connecting embeddings, FAISS vector store, and document extraction."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from backend.app.chunking import ChunkingConfig, DocumentChunk, chunk_extraction_result
    from backend.app.document_processor import SUPPORTED_EXTENSIONS, extract_text
    from backend.app.document_store import get_document_registry
    from backend.app.embeddings import (
        BaseEmbeddingService,
        SentenceTransformerEmbeddingService,
        get_embedding_service,
    )
    from backend.app.vector_store import FAISSVectorStore
except ImportError:
    from app.chunking import ChunkingConfig, DocumentChunk, chunk_extraction_result
    from app.document_processor import SUPPORTED_EXTENSIONS, extract_text
    from app.document_store import get_document_registry
    from app.embeddings import (
        BaseEmbeddingService,
        SentenceTransformerEmbeddingService,
        get_embedding_service,
    )
    from app.vector_store import FAISSVectorStore


class RetrievalService:
    """Retrieval service managing document indexing and multilingual semantic search."""

    def __init__(
        self,
        embedding_service: BaseEmbeddingService,
        vector_store: FAISSVectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def index_document(
        self,
        document_id: str,
        storage_dir: Path,
        config: Optional[ChunkingConfig] = None,
    ) -> Dict[str, Any]:
        """Locate an uploaded document, extract its text, chunk it, embed it, and index it into FAISS."""
        clean_doc_id = document_id.strip()
        if not clean_doc_id:
            raise ValueError("Document ID cannot be empty.")

        registry = get_document_registry(storage_dir)
        doc_record = registry.get_document(clean_doc_id)

        found_path: Optional[Path] = None
        original_filename: Optional[str] = None
        canonical_doc_id: str = clean_doc_id

        if doc_record:
            stored_name = doc_record.get("stored_filename", "")
            target_file = storage_dir / stored_name
            if target_file.is_file():
                found_path = target_file
                original_filename = doc_record.get("filename", target_file.name)
                canonical_doc_id = doc_record.get("document_id", clean_doc_id)

        if not found_path:
            # Fallback for direct disk files or extensions
            for ext in SUPPORTED_EXTENSIONS:
                candidate = storage_dir / f"{clean_doc_id}{ext}"
                if candidate.is_file():
                    found_path = candidate
                    original_filename = candidate.name
                    canonical_doc_id = candidate.stem
                    break

            if not found_path:
                direct = storage_dir / clean_doc_id
                if direct.is_file() and direct.suffix.lower() in SUPPORTED_EXTENSIONS:
                    found_path = direct
                    original_filename = direct.name
                    canonical_doc_id = direct.stem

        if not found_path:
            raise FileNotFoundError(
                f"Document with ID '{clean_doc_id}' was not found in storage directory."
            )

        # 1. Extract text and sections with preserved original filename
        extraction_result = extract_text(found_path, original_filename=original_filename)

        # 2. Chunk document
        chunks = chunk_extraction_result(
            extraction_result,
            document_id=canonical_doc_id,
            config=config,
        )

        if not chunks:
            raise ValueError(
                f"Document '{found_path.name}' yielded zero extractable chunks."
            )

        # 3. Generate embeddings
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # 4. Add to vector store (handles replacement if previously indexed)
        indexed_count = self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
            document_id=canonical_doc_id,
        )

        # 5. Mark as indexed in document registry
        registry.mark_as_indexed(
            document_id=canonical_doc_id,
            chunks_indexed=indexed_count,
        )

        status_info = self.vector_store.get_status()

        return {
            "document_id": canonical_doc_id,
            "filename": original_filename or extraction_result.get("filename", found_path.name),
            "chunks_indexed": indexed_count,
            "total_chunks_in_index": status_info["total_chunks"],
            "total_documents_in_index": status_info["total_documents"],
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Embed query and search the vector store for top-k matching chunks."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty or whitespace.")

        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer >= 1, got {top_k}")

        clean_query = query.strip()
        query_vector = self.embedding_service.embed_query(clean_query)

        results = self.vector_store.search(
            query_vector=query_vector,
            top_k=top_k,
            min_score=min_score,
        )
        return results

    def get_status(self) -> Dict[str, Any]:
        """Return the vector store status and metadata."""
        return self.vector_store.get_status()


_retrieval_service_instance: Optional[RetrievalService] = None


def create_retrieval_service(
    index_dir: Path | str,
    embedding_service: Optional[BaseEmbeddingService] = None,
) -> RetrievalService:
    """Factory creating a configured RetrievalService instance."""
    embed_svc = embedding_service or get_embedding_service()
    vstore = FAISSVectorStore(
        index_dir=index_dir,
        dimension=embed_svc.dimension,
        model_name=embed_svc.model_name,
        auto_load=True,
    )
    return RetrievalService(embedding_service=embed_svc, vector_store=vstore)

