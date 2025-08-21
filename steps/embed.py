from zenml import step
from typing import List, Dict
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

@step
def embed_step(chunks: List[Dict]) -> Dict:
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    vecs = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    points = []
    for c, v in zip(chunks, vecs):
        points.append({
            "id": c["chunk_id"],
            "vector": v.tolist(),
            "payload": {"path": c["path"], "text": c["text"]}
        })
    return {"dimension": len(vecs[0]), "points": points}
