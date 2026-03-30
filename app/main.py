from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import AsyncOpenAI
from contextlib import asynccontextmanager

from app.config import OPENROUTER_API_KEY, MODEL_NAME
from app.rag import initialize_rag, retrieve_context
from app.memory import get_session_history, add_turn_to_memory

# A 'lifespan' to build the FAISS index exactly once when the server starts.
@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_rag()
    yield

app = FastAPI(title="Acme HR Chatbot", lifespan=lifespan)

# Switched to AsyncOpenAI so the server can handle many employees at the same time.
client = AsyncOpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
)

# Using Pydantic models to ensure the incoming data is exactly what is expected.
# This prevents "JSON decode errors" and makes the API much more stable.
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

class ChatResponse(BaseModel):
    reply: str

# Added a health endpoint so the Docker container can tell if the service is running
@app.get("/health")
async def health_check():
    return {"status": "ok"}


# Main engine that combines RAG  and Memory (context)
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not OPENROUTER_API_KEY:
        raise HTTPException(status_code=500, detail="API Key missing in environment.")

    try:
        context = retrieve_context(request.message)
        
        # Get the last few messages for this specific user
        history = get_session_history(request.session_id)

        system_prompt = f"Use this context to answer: {context}"
        
        # Build the full conversation System Instructions + Past Chat + New Question
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": request.message})

        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
            max_tokens=500,  
        )
        
        reply = response.choices[0].message.content.strip()
        
        # Save the answer to memory so the bot remembers it for the next follow-up
        add_turn_to_memory(request.session_id, request.message, reply)
        
        return ChatResponse(reply=reply)
        
    except Exception as e:
        # Added error handling for clear message if the AI provider is down
        raise HTTPException(status_code=500, detail=str(e))