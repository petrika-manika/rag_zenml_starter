import os
import argparse
from dotenv import load_dotenv
from zenml import pipeline
from steps.collect import collect_step
from steps.clean import clean_step
from steps.chunk import chunk_step
from steps.embed import embed_step
from steps.index import index_step

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True, help="Folder with .txt/.md/.pdf files")
    p.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "personal_notes"), help="Qdrant collection name")
    return p.parse_args()

@pipeline
def rag_feature_pipeline(input_dir: str, collection: str):
    raw_docs = collect_step(input_dir=input_dir)
    cleaned_docs = clean_step(docs=raw_docs)
    chunks = chunk_step(docs=cleaned_docs)
    embeddings = embed_step(chunks=chunks)
    index_step(embeddings=embeddings, collection=collection)

if __name__ == "__main__":
    load_dotenv()
    args = parse_args()
    rag_feature_pipeline(args.input_dir, args.collection)()
