import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
import httpx

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "personal_notes")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM Config
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")  # ChatCompletion deployment name

model = SentenceTransformer(EMBEDDING_MODEL)
qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
app = FastAPI(title="RAG Query API", version="0.1.0")

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

def _search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    qv = model.encode([query], normalize_embeddings=True)[0].tolist()
    res = qdrant.search(
        collection_name=COLLECTION,
        query_vector=qv,
        limit=top_k,
    )
    out = []
    for r in res:
        payload = r.payload or {}
        out.append({
            "score": r.score,
            "text": payload.get("text", ""),
            "path": payload.get("path", ""),
        })
    return out

async def _call_openai_chat(context: str, question: str) -> str:
    """Use OpenAI or Azure OpenAI if configured; else return context."""
    if AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT:
        # Azure OpenAI (Chat Completions)
        url = f"{AZURE_OPENAI_ENDPOINT}/openai/deployments/{AZURE_OPENAI_DEPLOYMENT}/chat/completions?api-version=2024-06-01"
        headers = {"api-key": AZURE_OPENAI_API_KEY, "Content-Type": "application/json"}
        payload = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that answers using ONLY the provided context."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer succinctly and cite file paths in parentheses."}
            ]
        }
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
    elif OPENAI_API_KEY:
        # OpenAI (Chat Completions)
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that answers using ONLY the provided context."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer succinctly and cite file paths in parentheses."}
            ]
        }
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
    else:
        return "No LLM configured. Top matching context:\n\n" + context

from fastapi import Body

@app.post("/ask")
async def ask(req: AskRequest = Body(...)):
    hits = _search(req.question, req.top_k)
    context = "\n\n".join([f"[{i+1}] ({h['path']})\n{h['text']}" for i, h in enumerate(hits)])
    answer = await _call_openai_chat(context=context, question=req.question)
    return {"answer": answer, "hits": hits}
