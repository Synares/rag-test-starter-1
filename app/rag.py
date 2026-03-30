import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import KB_PATH

# used a local embedding model to avoid extra API costs and latency.
embedder = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.IndexFlatL2(384) 
stored_chunks = []

# Instead of reading the whole file, I chop it into pieces.
# The overlap ensures we don't cut a sentence or a date in half accidentally.

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

# This runs once at startup so the server is ready immediately.
# It converts the text file into a searchable mathematical index (FAISS).

def initialize_rag():
    global stored_chunks
    with open(KB_PATH, "r", encoding="utf-8") as f:
        full_text = f.read()
    stored_chunks = chunk_text(full_text)
    embeddings = embedder.encode(stored_chunks, convert_to_numpy=True)
    index.add(embeddings)
    print(f"RAG Ready: Indexed {len(stored_chunks)} chunks.")

# Instead of sending 100% of the file to the AI, I only send the 3 most relevant parts.

def retrieve_context(query: str, top_k: int = 3) -> str:
    query_vector = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, top_k)
    retrieved = [stored_chunks[idx] for idx in indices[0] if idx < len(stored_chunks)]
    return "\n\n".join(retrieved)