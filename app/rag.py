import os
import re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)

KB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "kb_data.txt")

class RAGSystem:
    def __init__(self, model_name="all-MiniLM-L6-v2", chunk_size=500, chunk_overlap=100):
        self.encoder = SentenceTransformer(model_name)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index = None
        self.metadata_store = []
        
        # We will build the index on initialization
        self._build_index()

    def _extract_effective_dates(self, text: str) -> list[str]:
        """Extracts years and specific months to use as time-sensitive metadata."""
        dates = set(re.findall(r'\b(2023|2024|2025)\b', text))
        months = set(re.findall(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\b', text))
        return list(dates) + list(months)

    def _chunk_text(self, text: str, section_title: str) -> list[dict]:
        """Chunks text while ensuring overlap and prepending the section title."""
        words = text.split()
        chunks = []
        
        # If the section is very short, just return it as one chunk
        if len(text) <= self.chunk_size:
            return [{
                "section": section_title,
                "effective_date": self._extract_effective_dates(text),
                "chunk_text": f"{section_title}\n{text}".strip()
            }]

        # Word-based chunking that approximates character length
        current_chunk_words = []
        current_length = 0
        
        i = 0
        while i < len(words):
            word = words[i]
            current_chunk_words.append(word)
            current_length += len(word) + 1  # +1 for space
            
            if current_length >= self.chunk_size:
                chunk_str = " ".join(current_chunk_words)
                chunks.append({
                    "section": section_title,
                    "effective_date": self._extract_effective_dates(chunk_str),
                    "chunk_text": f"{section_title}\n{chunk_str}".strip()
                })
                
                # Backtrack to create overlap
                overlap_length = 0
                backtrack_words = []
                for w in reversed(current_chunk_words):
                    if overlap_length >= self.chunk_overlap:
                        break
                    backtrack_words.insert(0, w)
                    overlap_length += len(w) + 1
                
                current_chunk_words = backtrack_words
                current_length = overlap_length
            i += 1
            
        # Add any remaining words as the last chunk
        if current_chunk_words and current_length > self.chunk_overlap:
            chunk_str = " ".join(current_chunk_words)
            chunks.append({
                "section": section_title,
                "effective_date": self._extract_effective_dates(chunk_str),
                "chunk_text": f"{section_title}\n{chunk_str}".strip()
            })
            
        return chunks

    def _build_index(self):
        """Reads kb_data.txt, chunks by section, embeds, and builds FAISS index."""
        if not os.path.exists(KB_PATH):
            logger.warning(f"Knowledge base not found at {KB_PATH}")
            return

        with open(KB_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by SECTION header
        # regex looks for "SECTION X — TITLE"
        sections_raw = re.split(r'(SECTION \d+ — [^\n]+)', content)
        
        all_chunks = []
        
        # sections_raw[0] is preamble before first section
        # Then it alternates: header, content, header, content
        for i in range(1, len(sections_raw), 2):
            section_title = sections_raw[i].strip()
            section_content = sections_raw[i+1].strip()
            
            # Clean up the visual separator line (──────)
            section_content = re.sub(r'─+', '', section_content).strip()
            
            section_chunks = self._chunk_text(section_content, section_title)
            all_chunks.extend(section_chunks)

        self.metadata_store = all_chunks
        
        # Generate embeddings
        texts_to_embed = [c["chunk_text"] for c in all_chunks]
        if not texts_to_embed:
            return
            
        embeddings = self.encoder.encode(texts_to_embed, convert_to_numpy=True)
        
        # Initialize FAISS index
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(embeddings)
        logger.info(f"Built FAISS index with {len(all_chunks)} chunks.")

    def retrieve_context(self, query: str, k: int = 4) -> list[dict]:
        """
        Retrieves top-k chunks.
        Applies heuristic boosting for exact date matches and FAQ queries.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # We fetch a larger pool (e.g. k*2) to manually sort and boost
        fetch_k = min(k * 3, self.index.ntotal)
        query_emb = self.encoder.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, fetch_k)

        query_dates = self._extract_effective_dates(query)
        is_faq_query = query.lower().startswith(("how many", "when does", "can i", "what is"))

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            chunk_meta = self.metadata_store[idx]
            base_score = 1.0 / (distances[0][i] + 1e-5) # Convert distance to a similarity score

            # Apply boosting
            boost = 1.0
            
            # 1. Date match boost
            chunk_dates = chunk_meta["effective_date"]
            if query_dates:
                # If query mentions a date, boost chunks that share that date
                intersection = set(query_dates).intersection(set(chunk_dates))
                if intersection:
                    boost *= 1.5
                else:
                    # Penalize chunks that have dates, but none match the query's dates
                    # (helps filter out wrong-year policy)
                    if chunk_dates:
                        boost *= 0.5

            # 2. FAQ boost
            if is_faq_query and "SECTION 9" in chunk_meta["section"]:
                boost *= 1.3

            final_score = base_score * boost
            results.append({
                "score": final_score,
                "metadata": chunk_meta
            })

        # Sort by final boosted score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        
        # Return top-k
        top_results = results[:k]
        
        # Log retrieved chunks for interview verification
        logger.info(f"Query: '{query}'")
        for rank, res in enumerate(top_results):
            meta = res['metadata']
            logger.info(f"  Rank {rank+1} | Section: {meta['section']} | Dates: {meta['effective_date']} | Score: {res['score']:.4f}")

        return [res["metadata"] for res in top_results]

# Global singleton instance to be initialized on startup
rag_system = None

def get_rag_system() -> RAGSystem:
    return rag_system

def init_rag():
    global rag_system
    rag_system = RAGSystem()
