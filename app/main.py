import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

from app.config import settings
from app.rag import init_rag, get_rag_system
from app.memory import get_memory_store

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = AsyncOpenAI(
    api_key=settings.openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing RAG FAISS index from knowledge base...")
    init_rag()
    yield
    logger.info("Shutting down...")

app = FastAPI(title="Acme HR Chatbot", lifespan=lifespan)

class ChatRequest(BaseModel):
    message: str
    session_id: str = Field(default="default_session", description="Session identifier")

class ChatResponse(BaseModel):
    reply: str

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    rag = get_rag_system()
    memory = get_memory_store()
    
    query = request.message
    
    # 1. Retrieve Context from FAISS
    chunks = rag.retrieve_context(query, k=4)
    if not chunks:
        context_str = "No specific policy context found."
    else:
        context_str = "\n\n".join([c["chunk_text"] for c in chunks])
        
    # Extract query dates to store in turn metadata
    date_context = rag._extract_effective_dates(query)
        
    # 2. Get Sliding-Window Conversation History
    history_str = memory.format_history_for_prompt(request.session_id)
    
    # 3. Assemble Date-Aware & Section-Aware Prompt
    system_prompt = f"""You are an HR assistant for Acme Corporation. Answer using ONLY the provided context.
If the query refers to a specific year or date, pick the context chunks matching that year.
If the answer is not found in the Context provided below, strictly say "I don't know". Do not hallucinate or use external knowledge.

PAY CLOSE ATTENTION TO EFFECTIVE DATES AND POLICY TIMELINES. Do not output old policies if a new one is effective for the user's queried date.

Context:
{context_str}

Conversation History:
{history_str}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question:\n{query}"}
    ]
    
    logger.info(f"Sending prompt to OpenRouter model ({settings.model_name})...")
    try:
        response = await client.chat.completions.create(
            model=settings.model_name,
            messages=messages,
            temperature=0.1,  # low temp for deterministic factual answers
            max_tokens=500
        )
        reply = response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error calling OpenRouter: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")
        
    # 4. Save turn to Session Memory
    memory.add_turn(request.session_id, query, date_context, reply)
    
    return ChatResponse(reply=reply)
