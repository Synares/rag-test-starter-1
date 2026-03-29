from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

from app.config import Settings, get_settings
from app.memory import SessionMemoryStore
from app.rag import RagEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class AppState:
    settings: Settings
    client: AsyncOpenAI
    rag: RagEngine
    memory: SessionMemoryStore


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    client = AsyncOpenAI(api_key=settings.openrouter_api_key, base_url=settings.base_url)
    rag = RagEngine(settings=settings, client=client)
    await rag.build_index()

    state.settings = settings
    state.client = client
    state.rag = rag
    state.memory = SessionMemoryStore(
        max_turns=settings.memory_turns,
        token_warning_limit=settings.token_warning_limit,
    )

    yield


app = FastAPI(title="Acme HR Chatbot", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "model": state.settings.model_name}


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, x_session_id: str | None = Header(default=None)) -> ChatResponse:
    session_id = (payload.session_id or x_session_id or "default").strip()
    if not session_id:
        session_id = "default"

    try:
        retrieved = await state.rag.retrieve(payload.message)
        memory_messages = await state.memory.get_messages(session_id)

        context_block = "\n\n".join(
            f"[Chunk {idx + 1} | score={chunk.score:.3f}]\n{chunk.text}"
            for idx, chunk in enumerate(retrieved)
        )

        system_prompt = (
            "You are an HR assistant for Acme Corporation. "
            "Answer only using the retrieved policy snippets. "
            "If policy dates conflict, prefer the snippet that best matches the user's year and ask a clarification if needed. "
            "If the answer is not present, clearly say you do not have enough information.\n\n"
            "=== Retrieved policy snippets ===\n"
            f"{context_block}\n"
            "=== End snippets ==="
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        messages.extend(memory_messages)
        messages.append({"role": "user", "content": payload.message})

        completion = await state.client.chat.completions.create(
            model=state.settings.model_name,
            messages=messages,
            temperature=0.2,
        )

        reply = (completion.choices[0].message.content or "").strip()
        if not reply:
            raise RuntimeError("Model returned an empty response.")

        await state.memory.add_turn(session_id, payload.message, reply)
        return ChatResponse(reply=reply, session_id=session_id)

    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
