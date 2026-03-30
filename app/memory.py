import os
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MEMORY_WINDOW_SIZE = int(os.getenv("MEMORY_WINDOW_SIZE", "5"))
sessions_memory: Dict[str, List[Dict[str, str]]] = {}

 # Provides a safe way to monitor usage without crashing the app.
def estimate_tokens(char_count: int) -> int:
   
    return char_count // 4

# Added session tracking so User A and User B don't see each other's data.
# This turns a stateless bot into a real conversational service.
def get_session_history(session_id: str) -> List[Dict[str, str]]:
   
    if session_id not in sessions_memory:
        sessions_memory[session_id] = []
    return sessions_memory[session_id]


# Prevents the prompt from getting too long and exceeding the AI's limit.
def add_turn_to_memory(session_id: str, user_message: str, assistant_reply: str):
   
    history = get_session_history(session_id)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_reply})
    
    max_messages = MEMORY_WINDOW_SIZE * 2
    if len(history) > max_messages:
        sessions_memory[session_id] = history[-max_messages:]
        
    # Log a warning if the conversation is getting too "expensive" in tokens.
    total_chars = sum(len(m["content"]) for m in sessions_memory[session_id])
    if estimate_tokens(total_chars) > 2000:
        logger.warning(f"Session {session_id} is using a lot of tokens.")