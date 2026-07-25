"""
Stage 2: Preprocessing
-----------------------
Cleans raw listing fields (price, size, bedrooms, location, down payment)
and builds two text representations of each listing's description:

- clean_description: heavy NLP-cleaned text (lowercased, punctuation and
  stopwords removed, lemmatized) - useful for analysis / vocabulary stats.
- search_text: a lighter-touch normalization combined with listing
  metadata (type, compound, district, city, bedrooms, maid room). This is
  what gets embedded and searched in later stages.

Run:
    python 02_preprocessing.py
"""

import pathlib
import re
import string

import numpy as np
import pandas as pd
import nltk

BASE_DIR = pathlib.Path(__file__).resolve().parent
IN_PATH = BASE_DIR / "data" / "interim" / "01_documents.csv"
OUT_PATH = BASE_DIR / "data" / "interim" / "02_preprocessed.csv"

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
PHONE_PATTERN = re.compile(r"\b(?:\+?20)?01[0125]\d{8}\b")
NEGATION_WORDS = {"not", "no", "never", "without", "n't", "nor"}


def _ensure_nltk_resources() -> None:
    for resource, path in [
        ("wordnet", "corpora/wordnet"),
        ("stopwords", "corpora/stopwords"),
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def clean_price(value):
    if pd.isna(value):
        return np.nan
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return np.nan


def clean_size_sqm(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"([\d,]+)\s*sqm", str(value))
    return float(match.group(1).replace(",", "")) if match else np.nan


def clean_bedrooms(value):
    if pd.isna(value):
        return np.nan, False
    text = str(value).strip().lower()
    has_maid = "maid" in text
    number_part = text.split("+")[0].replace("maid", "").strip()
    if number_part == "studio":
        return 0, has_maid
    try:
        return float(number_part), has_maid
    except ValueError:
        return np.nan, has_maid


def parse_location(value):
    if pd.isna(value):
        return pd.Series({"governorate": np.nan, "city": np.nan, "district": np.nan, "compound": np.nan})
    parts = [p.strip() for p in str(value).split(",")]
    governorate = parts[-1] if len(parts) >= 1 else np.nan
    city = parts[-2] if len(parts) >= 2 else np.nan
    district = parts[-3] if len(parts) >= 3 else np.nan
    compound = parts[0] if len(parts) >= 4 else np.nan
    return pd.Series({"governorate": governorate, "city": city, "district": district, "compound": compound})


def clean_down_payment(value):
    if pd.isna(value):
        return 0.0
    cleaned = re.sub(r"[^\d]", "", str(value))
    return float(cleaned) if cleaned else 0.0


def clean_structured_fields(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["price_egp"] = df["price"].apply(clean_price)
    df["area_sqm"] = df["size"].apply(clean_size_sqm)

    parsed = df["bedrooms"].apply(clean_bedrooms)
    df["bedrooms_num"] = parsed.apply(lambda x: x[0])
    df["has_maid_room"] = parsed.apply(lambda x: x[1])

    df["bathrooms_num"] = pd.to_numeric(df["bathrooms"], errors="coerce")
    df = pd.concat([df, df["location"].apply(parse_location)], axis=1)
    df["available_from_date"] = pd.to_datetime(df["available_from"], format="%d %b %Y", errors="coerce")
    df["down_payment_egp"] = df["down_payment"].apply(clean_down_payment)

    df["type"] = df["type"].astype("category")
    df["payment_method"] = df["payment_method"].astype("category")

    df["price_per_sqm"] = df["price_egp"] / df["area_sqm"]
    df["description_word_count"] = df["description"].str.split().str.len()
    return df


def build_text_cleaners():
    """Return (clean_text_full, normalize_light) bound to loaded NLTK resources."""
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    stop_words = set(stopwords.words("english")) - NEGATION_WORDS
    lemmatizer = WordNetLemmatizer()

    def clean_text_full(text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = URL_PATTERN.sub(" ", text)
        text = PHONE_PATTERN.sub(" ", text)
        text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
        text = re.sub(r"\d+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)

    def normalize_light(text):
        if not isinstance(text, str):
            return ""
        text = URL_PATTERN.sub(" ", text)
        text = PHONE_PATTERN.sub(" ", text)
        text = text.lower()
        text = re.sub(r"[\-_=~]{2,}", " ", text)
        text = re.sub(r"[^a-z0-9.,\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    return clean_text_full, normalize_light


def build_search_text(row, normalize_light) -> str:
    metadata_bits = [
        str(row["type"]) if pd.notna(row["type"]) else "",
        str(row["compound"]) if pd.notna(row["compound"]) else "",
        str(row["district"]) if pd.notna(row["district"]) else "",
        str(row["city"]) if pd.notna(row["city"]) else "",
        f"{int(row['bedrooms_num'])} bedrooms" if pd.notna(row["bedrooms_num"]) else "",
        "maid room" if row["has_maid_room"] else "",
    ]
    metadata_text = " ".join(b for b in metadata_bits if b).lower()
    return f"{metadata_text} {normalize_light(row['description'])}".strip()


def preprocess(df_docs: pd.DataFrame) -> pd.DataFrame:
    _ensure_nltk_resources()

    df = clean_structured_fields(df_docs)

    clean_columns = [
        "url", "description", "description_word_count",
        "price_egp", "price_per_sqm", "type", "area_sqm",
        "bedrooms_num", "has_maid_room", "bathrooms_num",
        "governorate", "city", "district", "compound",
        "available_from_date", "payment_method", "down_payment_egp",
    ]
    df_clean = df[clean_columns].reset_index(drop=True)
    df_clean["property_id"] = df_clean.index

    clean_text_full, normalize_light = build_text_cleaners()
    df_clean["clean_description"] = df_clean["description"].apply(clean_text_full)
    df_clean["search_text"] = df_clean.apply(lambda row: build_search_text(row, normalize_light), axis=1)

    return df_clean


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_docs = pd.read_csv(IN_PATH)
    df_clean = preprocess(df_docs)
    df_clean.to_csv(OUT_PATH, index=False)
    print(f"Cleaned shape: {df_clean.shape}")
    print(f"Saved preprocessed data -> {OUT_PATH}")


if __name__ == "__main__":
    main()
