"""
Stage 6: Context Retrieval
-----------------------------
Given a user query, embeds it with the same sentence-transformers model
used in stage 4, queries the ChromaDB collection built in stage 5, and
assembles a word-budgeted context block (with numbered [Source N] tags)
ready to be dropped into a prompt in 07_prompting.py.

Filenames starting with a digit can't be imported with a normal
`import` statement, so other files load this one with importlib, e.g.
(as done in streamlit_app.py):

    import importlib
    retrieve_context = importlib.import_module("06_retrieve_context").retrieve_context
    package = retrieve_context("2 bedroom apartment in New Cairo")
"""

import pathlib

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = pathlib.Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "real_estate_listings"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_collection = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def retrieve_context(query: str, k: int = 5, word_budget: int = 350) -> dict:
    """Retrieve top-k listings for `query` and build a citation-ready context block."""
    model = _get_model()
    collection = _get_collection()

    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]

    results = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    evidence_blocks = []
    sources = []
    total_words = 0

    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
        block = f"[Source {i}] {doc}"
        block_words = len(block.split())
        if total_words + block_words > word_budget and evidence_blocks:
            break
        evidence_blocks.append(block)
        total_words += block_words
        sources.append({"source_number": i, "similarity": round(1 - dist, 4), **meta})

    return {
        "query": query,
        "context_text": "\n\n".join(evidence_blocks),
        "sources": sources,
        "word_count": total_words,
    }


if __name__ == "__main__":
    demo_query = "furnished apartment in New Cairo under 4 million with 3 bedrooms"
    package = retrieve_context(demo_query, k=3)
    print(package["context_text"])
    print(f"\n[word budget used: {package['word_count']}]")
