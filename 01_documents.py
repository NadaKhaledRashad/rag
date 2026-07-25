"""
Stage 1: Documents
-------------------
Loads the raw real estate listings CSV and performs a light validation
pass (dropping rows with no description, since a listing with no text
has nothing to search or retrieve). Saves a clean "documents" table that
the rest of the pipeline (02_preprocessing.py onward) builds on.

Run:
    python 01_documents.py
"""

import pathlib

import pandas as pd

BASE_DIR = pathlib.Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "raw" / "egypt_real_estate_listings.csv"
OUT_PATH = BASE_DIR / "data" / "interim" / "01_documents.csv"


def load_documents(raw_path: pathlib.Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw listings CSV and drop rows with no description."""
    df_raw = pd.read_csv(raw_path)
    print(f"Raw shape: {df_raw.shape}")

    df_docs = df_raw[df_raw["description"].notna()].copy()
    df_docs = df_docs.reset_index(drop=True)
    df_docs["property_id"] = df_docs.index

    print(f"Documents shape (after dropping empty descriptions): {df_docs.shape}")
    return df_docs


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_docs = load_documents()
    df_docs.to_csv(OUT_PATH, index=False)
    print(f"Saved documents -> {OUT_PATH}")


if __name__ == "__main__":
    main()
