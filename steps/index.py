from zenml import step
from typing import Dict
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

@step
def index_step(embeddings: Dict, collection: str) -> None:
    dim = embeddings["dimension"]
    points = embeddings["points"]
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    # Create collection if not exists
    if collection not in [c.name for c in client.get_collections().collections]:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )
    # Upsert
    client.upsert(
        collection_name=collection,
        points=[PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"]) for p in points]
    )
    print(f"Upserted {len(points)} points into collection '{collection}'.")
