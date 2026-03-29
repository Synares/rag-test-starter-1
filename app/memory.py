import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    user: str
    assistant: str


class SessionMemoryStore:
    """In-memory sliding window of conversation turns, scoped per session."""

    def __init__(self, max_turns: int, token_warning_limit: int) -> None:
        self._max_turns = max_turns
        self._token_warning_limit = token_warning_limit
        self._sessions: dict[str, Deque[Turn]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, str]]) -> int:
        total_chars = sum(len(message.get("content", "")) for message in messages)
        return max(1, total_chars // 4)

    async def get_messages(self, session_id: str) -> list[dict[str, str]]:
        async with self._lock:
            turns = list(self._sessions.get(session_id, deque()))

        messages: list[dict[str, str]] = []
        for turn in turns:
            messages.append({"role": "user", "content": turn.user})
            messages.append({"role": "assistant", "content": turn.assistant})

        estimate = self._estimate_tokens(messages)
        if estimate >= int(self._token_warning_limit * 0.8):
            logger.warning(
                "Session %s is near token budget: estimated=%s limit=%s",
                session_id,
                estimate,
                self._token_warning_limit,
            )

        return messages

    async def add_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        async with self._lock:
            turns = self._sessions.setdefault(session_id, deque(maxlen=self._max_turns))
            turns.append(Turn(user=user_message, assistant=assistant_message))
