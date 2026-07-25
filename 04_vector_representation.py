"""
Stage 4: Vector Representation
--------------------------------
Turns each chunk's embedding_text into a dense vector using
sentence-transformers ("all-MiniLM-L6-v2"). Kept as its own stage
(separate from the vector store in stage 5) so the embeddings can be
inspected and verified on their own - shape, vector norms, etc.

Run:
    python 04_vector_representation.py
"""

import json
import pathlib

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = pathlib.Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data" / "interim" / "03_chunks.jsonl"
EMB_DIR = BASE_DIR / "data" / "embeddings"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks(path: pathlib.Path = CHUNKS_PATH) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def encode_texts(model: SentenceTransformer, texts: list) -> np.ndarray:
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )


def main() -> None:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()

    model = get_embedding_model()
    texts = [c["embedding_text"] for c in chunks]
    ids = [c["id"] for c in chunks]

    embeddings = encode_texts(model, texts)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Sample vector norm (should be ~1.0): {np.linalg.norm(embeddings[0]):.4f}")

    np.save(EMB_DIR / "listing_embeddings.npy", embeddings.astype("float32"))
    np.save(EMB_DIR / "listing_ids.npy", np.array(ids))
    print(f"Saved embeddings -> {EMB_DIR}")


if __name__ == "__main__":
    main()
