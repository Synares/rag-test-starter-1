# Acme HR Chatbot — Technical Interview Starter

> **For internal use only — do not distribute.**

---

## What Is This?

This repository contains a deliberately **inefficient** chatbot prototype that answers employee questions about Acme Corporation's HR and Insurance policies.  
Your task is to re-architect it into a production-quality service.

---

## Getting Started (Candidates)

```bash
# 1. Create your own branch from main (use your name)
git checkout main
git checkout -b solution/your-name

# 2. Install dependencies
poetry install

# 3. Set up your API key
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY

# 4. Run the naive CLI bot to verify the baseline works
poetry run python naive_bot.py

# 5. When ready, push your branch and open a Pull Request against main
git push -u origin solution/your-name
```

> **Important:** Do **not** push directly to `main`. All work must be submitted as a Pull Request from your own branch (`solution/<your-name>`).

---

## Known Inefficiencies (the point of the exercise)

| # | Problem | Location |
|---|---------|----------|
| 1 | Reads **entire** `kb_data.txt` on every prompt | `load_entire_knowledge_base()` |
| 2 | **No conversation memory** — every turn is stateless | `build_prompt()` |
| 3 | **Synchronous/blocking** — will not scale | `ask()`, `main()` |
| 4 | No chunking, no embeddings, no vector index | entire file |

---

## Your Tasks

### Task 1 — Refactor: FastAPI Async Service

Convert `naive_bot.py` into a **FastAPI** application.

- All endpoints must use `async def`.
- Expose at minimum:
  - `POST /chat` — accepts `{ "message": "..." }`, returns `{ "reply": "..." }`
  - `GET /health` — liveness probe
- Add a `Dockerfile` and `docker-compose.yml` so the service can be started with:
  ```bash
  docker compose up --build
  ```
- Manage all dependencies with **Poetry** (no `requirements.txt` unless auto-generated from Poetry for the Docker build).

---

### Task 2 — RAG: Replace Full-File Injection

Replace the `load_entire_knowledge_base()` call with a proper **Retrieval-Augmented Generation** pipeline:

1. **Chunk** `kb_data.txt` into overlapping segments (choose a sensible size and overlap; justify your choice in a comment).
2. **Embed** each chunk using an embedding model (OpenAI-compatible endpoint on OpenRouter, or a local model — your choice).
3. **Index** embeddings in **FAISS** (`faiss-cpu` is already a dependency).
4. At query time, embed the user question and retrieve the **top-k** most relevant chunks.
5. Inject only those chunks into the prompt instead of the whole file.

> **Hint:** `kb_data.txt` contains intentionally overlapping policy dates (e.g., multiple effective dates for the same benefit).  
> A good RAG implementation should surface the *most relevant* chunk rather than dumping all overlapping sections into the prompt.

---

### Task 3 — Memory: Sliding-Window History

Implement a **sliding-window conversation memory** handler.

Requirements:

- Keep the last **N** turns of the conversation in memory (N should be configurable via an environment variable, default `5`).
- When the window is full, **drop the oldest turn** (a user+assistant pair) to stay within your token budget.
- The memory state must be **per-session** (use a session ID passed in the request body or as a header).
- Bonus: track estimated token count and log a warning when approaching a configurable limit.

---

### Task 4 — Model Selection & OpenRouter

Use a **free model** available on [OpenRouter](https://openrouter.ai/models?q=free).

**Requirements:**

- The model name must be stored in `.env` / environment variable `MODEL_NAME`.
- Your `docker-compose.yml` must pass `MODEL_NAME` through to the container.

**In this README, replace the placeholder section below with your choice and reasoning.**

---

#### 🤖 Model Choice *(candidate fills this in)*

| Field | Value |
|-------|-------|
| **Model ID** | `meta-llama/llama-3.1-8b-instruct:free` |
| **Reasoning** | The LLaMA 3.1 8B Instruct model offers one of the strongest instruction-following capabilities within the free tier on OpenRouter, which is absolutely critical for respecting RAG context constraints and date filtering. It also provides a sizable 128k context window and exceptionally low latency compared to larger generalized models, making it ideal for a fast retrieval pipeline. |

---

### Task 5 — DevOps: Docker Compose

Provide a working `docker-compose.yml` that:

- Builds the FastAPI image from a `Dockerfile` in the repo root.
- Mounts or copies `kb_data.txt` and `.env` into the container.
- Exposes the service on port `8000`.
- Includes a health-check that hits `GET /health`.

The grader will run exactly:

```bash
cp .env.example .env   # and fill in the API key
docker compose up --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "How many annual leave days do I get in 2024 with 6 years of service?"}'
```

Both commands must succeed.

---

## Evaluation Rubric

| Area | Weight | What We Look For |
|------|--------|-----------------|
| Correctness | 25% | FastAPI service boots; endpoints return expected JSON |
| RAG Quality | 25% | Retrieves relevant chunks; handles overlapping policy dates correctly |
| Memory | 15% | Sliding window works per-session; drops oldest turn cleanly |
| Code Quality | 15% | Clean async code, type hints, error handling, no dead code |
| Docker / DevOps | 10% | `docker compose up --build` works from a clean clone |
| Model Reasoning | 10% | Two thoughtful sentences with specific trade-off analysis |

---

## Project Structure (after completing the tasks)

```
.
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI app + routes
│   ├── rag.py            # Chunking, embedding, FAISS index
│   ├── memory.py         # Sliding-window session memory
│   └── config.py         # Settings / env vars
├── kb_data.txt           # Source knowledge base
├── naive_bot.py          # Original prototype (do not delete)
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Notes & Tips

- **Do not delete `naive_bot.py`** — the diff between the original and your solution is part of the assessment.
- The `kb_data.txt` file contains **deliberately ambiguous, overlapping policy sections** (e.g., the same benefit type appears with different effective dates). Your RAG chunking strategy and retrieval quality will be judged against questions that require distinguishing between these overlapping sections.
- You may add any additional Poetry dependencies you need — just update `pyproject.toml` and commit the lock file.
- Keep secrets out of version control; `.env` is already in `.gitignore` (add it if not present).

---

*Good luck!*
