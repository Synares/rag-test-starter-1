import logging
from collections import defaultdict
from app.config import settings

logger = logging.getLogger(__name__)

class SessionMemory:
    def __init__(self, window_size: int = settings.memory_window_size):
        self.window_size = window_size
        self.sessions = defaultdict(list)
        
    def add_turn(self, session_id: str, query: str, date_context: list[str], response: str):
        """Append a user+assistant turn, enforcing the sliding window size."""
        turn = {
            "query": query,
            "response": response,
            "date_context": date_context
        }
        self.sessions[session_id].append(turn)
        
        # enforce sliding window (drop oldest if exceeding limit)
        if len(self.sessions[session_id]) > self.window_size:
            self.sessions[session_id].pop(0)
            
        # evaluate and warn if tokens get too high
        self._check_token_limit(session_id)
        
    def get_history(self, session_id: str) -> list[dict]:
        """Return the list of conversational turns for the given session."""
        return self.sessions[session_id]
        
    def format_history_for_prompt(self, session_id: str) -> str:
        """Serializes the history into a block of text for the LLM prompt."""
        history = self.sessions[session_id]
        if not history:
            return "No previous conversation history."
            
        formatted = []
        for turn in history:
            dates = ", ".join(turn['date_context']) if turn['date_context'] else "None"
            formatted.append(f"User (Dates Context: {dates}): {turn['query']}\nAssistant: {turn['response']}")
            
        return "\n\n".join(formatted)
        
    def _check_token_limit(self, session_id: str):
        """Standard 1 token ~= 4 chars estimation."""
        total_chars = 0
        for turn in self.sessions[session_id]:
            total_chars += len(turn["query"]) + len(turn["response"]) + len(str(turn["date_context"]))
            
        estimated_tokens = total_chars / 4
        if estimated_tokens > 2000:
            logger.warning(f"Session '{session_id}' approaches context limits: ~{estimated_tokens} tokens")

# Global singleton
memory_store = SessionMemory()

def get_memory_store() -> SessionMemory:
    return memory_store
