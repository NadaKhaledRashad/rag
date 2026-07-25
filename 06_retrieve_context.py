"""
Stage 6: Context Retrieval
-----------------------------
Given a user query, embeds it with the same sentence-transformers model
used in stage 4, queries the ChromaDB collection built in stage 5, and
assembles a word-budgeted context block (with numbered [Source N] tags)
ready to be dropped into a prompt in 07_prompting.py.

If the ChromaDB store doesn't exist locally (e.g. on Streamlit Cloud,
where the store is too large to keep in the Git repo), it is downloaded
and extracted automatically from Google Drive on first use.
"""

import pathlib
import zipfile

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"

COLLECTION_NAME = "real_estate_listings"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Google Drive file ID for the pre-built chroma_db.zip
GDRIVE_FILE_ID = "1IrhMcdLFazWRzNjDjifhjAF4_Ek5AhcK"

_model = None
_collection = None


def _download_chroma_store() -> None:
    """Download and extract the pre-built ChromaDB store from Google Drive
    if it isn't already present locally."""
    import gdown

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "chroma_db.zip"

    print("chroma_db not found locally — downloading from Google Drive...")
    gdown.download(id=GDRIVE_FILE_ID, output=str(zip_path), quiet=False)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    zip_path.unlink(missing_ok=True)
    print("chroma_db downloaded and extracted.")


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
            _download_chroma_store()

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection