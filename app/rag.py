from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np
from openai import AsyncOpenAI

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievalChunk:
    text: str
    score: float


class RagEngine:
    def __init__(self, settings: Settings, client: AsyncOpenAI) -> None:
        self._settings = settings
        self._client = client
        self._chunks: list[str] = []
        self._index: faiss.IndexFlatIP | None = None
        self._use_remote_embeddings = True

    async def build_index(self) -> None:
        with open(self._settings.kb_path, "r", encoding="utf-8") as file_handle:
            kb_text = file_handle.read()

        self._chunks = self._chunk_text(
            kb_text,
            chunk_size=self._settings.chunk_size,
            overlap=self._settings.chunk_overlap,
        )

        if not self._chunks:
            raise RuntimeError("No chunks generated from knowledge base.")

        vectors = await self._embed_texts(self._chunks)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

        logger.info(
            "Built FAISS index with %s chunks and %s dimensions",
            len(self._chunks),
            vectors.shape[1],
        )

    async def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalChunk]:
        if not self._index or not self._chunks:
            raise RuntimeError("RAG index is not initialized.")

        k = min(top_k or self._settings.top_k, len(self._chunks))
        query_vector = await self._embed_texts([query])
        scores, ids = self._index.search(query_vector, k)

        results: list[RetrievalChunk] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            results.append(RetrievalChunk(text=self._chunks[int(idx)], score=float(score)))
        return results

    async def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self._use_remote_embeddings:
            try:
                response = await self._client.embeddings.create(
                    model=self._settings.embedding_model,
                    input=list(texts),
                )
                vectors = [item.embedding for item in response.data]
                return self._normalize(np.array(vectors, dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                self._use_remote_embeddings = False
                logger.warning(
                    "Falling back to local hash embeddings after remote embedding failure: %s",
                    exc,
                )

        local_vectors = [self._hash_embedding(text) for text in texts]
        return self._normalize(np.array(local_vectors, dtype=np.float32))

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    @staticmethod
    def _hash_embedding(text: str, dims: int = 1024) -> np.ndarray:
        vector = np.zeros(dims, dtype=np.float32)
        for token in re.findall(r"[A-Za-z0-9_\-]+", text.lower()):
            idx = hash(token) % dims
            vector[idx] += 1.0
        if np.count_nonzero(vector) == 0:
            vector[0] = 1.0
        return vector

    @staticmethod
    def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        """
        Use ~900-char chunks with 180-char overlap to keep policy sections coherent
        while preserving enough context across boundary lines like effective dates.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap >= chunk_size:
            overlap = max(0, chunk_size // 4)

        cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
        chunks: list[str] = []
        step = max(1, chunk_size - overlap)
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(text_len, start + chunk_size)

            # Prefer ending around natural boundaries without losing overlap.
            if end < text_len:
                boundary = cleaned.rfind("\n", start + (chunk_size // 2), min(text_len, end + 120))
                if boundary > start:
                    end = boundary

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_len:
                break

            next_start = end - overlap
            if next_start <= start:
                next_start = start + step
            start = next_start

        return chunks
