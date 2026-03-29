import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    model_name: str
    embedding_model: str
    base_url: str
    kb_path: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    memory_turns: int
    token_warning_limit: int


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_settings() -> Settings:
    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        model_name=os.getenv("MODEL_NAME", "openrouter/free").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-vl-1b-v2:free"
        ).strip(),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        kb_path=os.getenv("KB_PATH", os.path.join(os.path.dirname(os.path.dirname(__file__)), "kb_data.txt")),
        chunk_size=max(200, _int_env("RAG_CHUNK_SIZE", 900)),
        chunk_overlap=max(0, _int_env("RAG_CHUNK_OVERLAP", 180)),
        top_k=max(1, _int_env("RAG_TOP_K", 4)),
        memory_turns=max(1, _int_env("MEMORY_TURNS", 5)),
        token_warning_limit=max(500, _int_env("TOKEN_WARNING_LIMIT", 6000)),
    )
