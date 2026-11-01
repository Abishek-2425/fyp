"""FAISS Vector Store module with atomic JSON metadata persistence."""

import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import faiss
import numpy as np

INDEX_FILENAME = "index.faiss"
METADATA_FILENAME = "metadata.json"
INFO_FILENAME = "index_info.json"


class FAISSVectorStore:
    """A thread-safe FAISS vector store with atomic persistence and metadata tracking."""

    def __init__(
        self,
        index_dir: Path | str,
        dimension: int = 384,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        auto_load: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.dimension = dimension
        self.model_name = model_name
        self._lock = threading.RLock()

        self.index: Optional[faiss.IndexIDMap2] = None
        # metadata mapping: str(vector_id) -> dict
        self.metadata: Dict[str, Dict[str, Any]] = {}
        # document mapping: document_id -> set of vector_ids
        self._doc_to_vector_ids: Dict[str, Set[int]] = {}
        self._next_vector_id: int = 1

        self.index_dir.mkdir(parents=True, exist_ok=True)

        if auto_load and self._index_files_exist():
            self.load()
        else:
            self._init_empty_index()

    def _index_files_exist(self) -> bool:
        """Check if both the FAISS index and metadata files exist."""
        return (
            (self.index_dir / INDEX_FILENAME).is_file()
            and (self.index_dir / METADATA_FILENAME).is_file()
        )

    def _init_empty_index(self) -> None:
        """Initialize an empty in-memory FAISS IndexIDMap2 with IndexFlatIP."""
        base_index = faiss.IndexFlatIP(self.dimension)
        self.index = faiss.IndexIDMap2(base_index)
        self.metadata = {}
        self._doc_to_vector_ids = {}
        self._next_vector_id = 1

    def load(self) -> None:
        """Load and validate the persisted FAISS index and metadata."""
        with self._lock:
            index_path = self.index_dir / INDEX_FILENAME
            meta_path = self.index_dir / METADATA_FILENAME

            if not index_path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(
                    f"Index files missing in {self.index_dir}. Both {INDEX_FILENAME} "
                    f"and {METADATA_FILENAME} must exist."
                )

            # Load metadata JSON first
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta_raw = json.load(f)
            except Exception as exc:
                raise ValueError(f"Corrupted or invalid metadata JSON in {meta_path}: {exc}") from exc

            # Load FAISS index
            try:
                loaded_index = faiss.read_index(str(index_path))
            except Exception as exc:
                raise ValueError(f"Failed to read FAISS index from {index_path}: {exc}") from exc

            if not isinstance(loaded_index, faiss.IndexIDMap2):
                # Wrap if needed
                loaded_index = faiss.IndexIDMap2(loaded_index)

            # Validate index dimension
            if loaded_index.d != self.dimension:
                raise ValueError(
                    f"Index dimension mismatch: stored index has dimension {loaded_index.d}, "
                    f"expected {self.dimension}."
                )

            # Validate vector count consistency
            vector_count = loaded_index.ntotal
            meta_count = len(meta_raw)
            if vector_count != meta_count:
                raise ValueError(
                    f"Consistency check failed: FAISS index contains {vector_count} vectors, "
                    f"but metadata file contains {meta_count} records."
                )

            self.index = loaded_index
            self.metadata = meta_raw

            # Rebuild document mapping and update next_vector_id
            self._doc_to_vector_ids = {}
            max_id = 0
            for vec_id_str, chunk_meta in self.metadata.items():
                vid = int(vec_id_str)
                if vid > max_id:
                    max_id = vid
                doc_id = chunk_meta.get("document_id", "unknown")
                if doc_id not in self._doc_to_vector_ids:
                    self._doc_to_vector_ids[doc_id] = set()
                self._doc_to_vector_ids[doc_id].add(vid)

            self._next_vector_id = max_id + 1

    def save(self) -> None:
        """Atomically persist the FAISS index, metadata, and summary info to disk."""
        with self._lock:
            if self.index is None:
                raise RuntimeError("Cannot save an uninitialized index.")

            tmp_index_path = self.index_dir / f"{INDEX_FILENAME}.tmp"
            tmp_meta_path = self.index_dir / f"{METADATA_FILENAME}.tmp"
            tmp_info_path = self.index_dir / f"{INFO_FILENAME}.tmp"

            try:
                # 1. Write FAISS index to temp file
                faiss.write_index(self.index, str(tmp_index_path))

                # 2. Write metadata to temp file
                with open(tmp_meta_path, "w", encoding="utf-8") as f:
                    json.dump(self.metadata, f, ensure_ascii=False, indent=2)

                # 3. Write summary info to temp file
                info = self.get_status_unlocked()
                with open(tmp_info_path, "w", encoding="utf-8") as f:
                    json.dump(info, f, ensure_ascii=False, indent=2)

                # 4. Atomic file replacement
                os.replace(tmp_index_path, self.index_dir / INDEX_FILENAME)
                os.replace(tmp_meta_path, self.index_dir / METADATA_FILENAME)
                os.replace(tmp_info_path, self.index_dir / INFO_FILENAME)
            except Exception:
                # Clean up temporary files on error
                for tmp_file in [tmp_index_path, tmp_meta_path, tmp_info_path]:
                    if tmp_file.exists():
                        try:
                            tmp_file.unlink()
                        except OSError:
                            pass
                raise

    def add_chunks(
        self,
        chunks: List[Any],
        embeddings: np.ndarray,
        document_id: Optional[str] = None,
    ) -> int:
        """Add chunks and embeddings for a document, automatically replacing existing document vectors."""
        with self._lock:
            if not chunks:
                return 0

            if len(chunks) != len(embeddings):
                raise ValueError(
                    f"Mismatch between chunks count ({len(chunks)}) and embeddings count ({len(embeddings)})."
                )

            vectors = np.asarray(embeddings, dtype=np.float32)
            if vectors.shape[-1] != self.dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.dimension}, got {vectors.shape[-1]}."
                )

            target_doc_id = document_id or getattr(chunks[0], "document_id", None)
            if target_doc_id is None and isinstance(chunks[0], dict):
                target_doc_id = chunks[0].get("document_id")

            # Replace/remove existing document vectors if reindexing
            if target_doc_id and target_doc_id in self._doc_to_vector_ids:
                self._remove_document_unlocked(target_doc_id)

            vector_ids = []
            for i, chunk in enumerate(chunks):
                vid = self._next_vector_id
                self._next_vector_id += 1
                vector_ids.append(vid)

                # Extract chunk dictionary
                chunk_dict = (
                    chunk.to_dict() if hasattr(chunk, "to_dict") else dict(chunk)
                )
                chunk_dict["vector_id"] = vid
                if target_doc_id and not chunk_dict.get("document_id"):
                    chunk_dict["document_id"] = target_doc_id

                self.metadata[str(vid)] = chunk_dict

                doc_key = chunk_dict.get("document_id", target_doc_id or "unknown")
                if doc_key not in self._doc_to_vector_ids:
                    self._doc_to_vector_ids[doc_key] = set()
                self._doc_to_vector_ids[doc_key].add(vid)

            id_array = np.array(vector_ids, dtype=np.int64)
            self.index.add_with_ids(vectors, id_array)

            self.save()
            return len(chunks)

    def _remove_document_unlocked(self, document_id: str) -> int:
        """Internal helper to remove document vectors without re-acquiring the lock."""
        vids = self._doc_to_vector_ids.get(document_id, set())
        if not vids:
            return 0

        id_array = np.array(list(vids), dtype=np.int64)
        self.index.remove_ids(id_array)

        for vid in vids:
            self.metadata.pop(str(vid), None)

        del self._doc_to_vector_ids[document_id]
        return len(vids)

    def remove_document(self, document_id: str) -> int:
        """Remove all chunks associated with a document ID from the index and metadata."""
        with self._lock:
            count = self._remove_document_unlocked(document_id)
            if count > 0:
                self.save()
            return count

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Search the FAISS index with a normalized query vector."""
        qv = np.asarray(query_vector, dtype=np.float32)
        if len(qv.shape) == 1:
            qv = np.expand_dims(qv, axis=0)

        if qv.shape[-1] != self.dimension:
            raise ValueError(
                f"Query vector dimension mismatch: expected {self.dimension}, got {qv.shape[-1]}."
            )

        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []

            actual_k = min(top_k, self.index.ntotal)
            if actual_k <= 0:
                return []

            distances, indices = self.index.search(qv, actual_k)

            results: List[Dict[str, Any]] = []
            row_dists = distances[0]
            row_indices = indices[0]

            for score, vid in zip(row_dists, row_indices):
                if vid == -1:
                    continue
                score_flt = float(score)
                if min_score is not None and score_flt < min_score:
                    continue

                meta = self.metadata.get(str(vid))
                if meta:
                    item = dict(meta)
                    item["similarity_score"] = round(score_flt, 6)
                    results.append(item)

            results.sort(key=lambda x: x["similarity_score"], reverse=True)
            return results

    def get_status_unlocked(self) -> Dict[str, Any]:
        """Internal helper for status dictionary."""
        total_vectors = self.index.ntotal if self.index else 0
        doc_ids = sorted(list(self._doc_to_vector_ids.keys()))
        return {
            "total_chunks": total_vectors,
            "total_documents": len(doc_ids),
            "embedding_dimension": self.dimension,
            "model_name": self.model_name,
            "document_ids": doc_ids,
        }

    def get_status(self) -> Dict[str, Any]:
        """Return the current vector store status."""
        with self._lock:
            return self.get_status_unlocked()

    def clear(self) -> None:
        """Clear all indexed vectors and metadata."""
        with self._lock:
            self._init_empty_index()
            self.save()
