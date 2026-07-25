# Egypt Real Estate RAG Assistant

## Setup
1. `pip install -r requirements.txt`
2. Put your dataset at `data/raw/egypt_real_estate_listings.csv`
3. Copy `.env.example` to `.env` and add your real `OPENROUTER_API_KEY` (never commit `.env`)

## Run the pipeline (in order, once)
```
python 01_documents.py
python 02_preprocessing.py
python 03_chunking.py
python 04_vector_representation.py
python 05_create_chroma_store.py
```
This builds `data/chroma_db/`, the persistent vector store the app queries.

## Run the app
```
streamlit run streamlit_app.py
```

## Notes
- `06_retrieve_context.py` and `07_prompting.py` are loaded by `streamlit_app.py`
  via `importlib` since filenames starting with a digit can't be used with a
  normal `import` statement.
- Re-running `05_create_chroma_store.py` rebuilds the collection from scratch
  (safe to re-run after changing the dataset or preprocessing).
- The original notebook used FAISS + a TF-IDF/BM25 hybrid retriever; this
  split version uses ChromaDB with pure semantic (embedding) retrieval to
  match the required `05_create_chroma_store.py` file and keep the pipeline
  simple per the project instructions. Ask if you'd like the BM25/hybrid
  scoring added back on top of Chroma.
