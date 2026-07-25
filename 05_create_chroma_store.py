"""
Stage 5: Vector Store (ChromaDB)
-----------------------------------
Loads the chunks (stage 3) and their embeddings (stage 4) into a
persistent ChromaDB collection on disk. This is the store that
06_retrieve_context.py queries at runtime.

Run:
    python 05_create_chroma_store.py
"""

import json
import pathlib

import numpy as np
import chromadb

BASE_DIR = pathlib.Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data" / "interim" / "03_chunks.jsonl"
EMB_DIR = BASE_DIR / "data" / "embeddings"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "real_estate_listings"


def load_chunks(path: pathlib.Path = CHUNKS_PATH) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks()
    embeddings = np.load(EMB_DIR / "listing_embeddings.npy")
    ids = np.load(EMB_DIR / "listing_ids.npy")

    assert len(chunks) == len(embeddings) == len(ids), \
        "chunks/embeddings/ids length mismatch"

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # تجهيز البيانات
    documents = [c["display_text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    embeddings_list = embeddings.tolist()
    ids_list = [str(i) for i in ids]

    # إضافة البيانات على دفعات
    BATCH_SIZE = 5000

    for start in range(0, len(ids_list), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(ids_list))

        collection.add(
            ids=ids_list[start:end],
            embeddings=embeddings_list[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

        print(f"Added batch {start} -> {end}")

    print(f"ChromaDB collection '{COLLECTION_NAME}' built: {collection.count()} vectors")
    print(f"Persisted -> {CHROMA_DIR}")


if __name__ == "__main__":
    main()