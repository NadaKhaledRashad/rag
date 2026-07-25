"""
Stage 3: Chunking
-------------------
Each listing's description is short (a few sentences), so we treat one
listing as one chunk rather than splitting it further. Every chunk
carries:

- embedding_text: the "search_text" from stage 2 (metadata + normalized
  description) - this is what gets embedded in stages 4/5.
- display_text: a short, human-readable evidence snippet used to build
  the context shown to the LLM and cited back to the user.
- metadata: structured fields (price, area, bedrooms, location, etc.)
  stored alongside the vector so results can be filtered and cited.

Run:
    python 03_chunking.py
"""

import json
import pathlib

import pandas as pd

BASE_DIR = pathlib.Path(__file__).resolve().parent
IN_PATH = BASE_DIR / "data" / "interim" / "02_preprocessed.csv"
OUT_PATH = BASE_DIR / "data" / "interim" / "03_chunks.jsonl"

MAX_SNIPPET_WORDS = 60


def build_display_text(row: pd.Series) -> str:
    desc_words = str(row["description"]).split()
    snippet = " ".join(desc_words[:MAX_SNIPPET_WORDS])
    if len(desc_words) > MAX_SNIPPET_WORDS:
        snippet += "..."

    location = ", ".join(
        str(p) for p in [row.get("compound"), row.get("district"), row.get("city")]
        if pd.notna(p)
    )
    delivery = (
        pd.to_datetime(row["available_from_date"]).strftime("%b %Y")
        if pd.notna(row.get("available_from_date"))
        else "unspecified"
    )

    return (
        f"{row['type']} in {location}\n"
        f"Price: {row['price_egp']:,.0f} EGP | Area: {row['area_sqm']:.0f} sqm | "
        f"Bedrooms: {row['bedrooms_num']:.0f} | Bathrooms: {row['bathrooms_num']:.0f} | "
        f"{'Maid room included' if row['has_maid_room'] else 'No maid room'} | "
        f"Payment: {row['payment_method']} | Delivery: {delivery}\n"
        f"Description: {snippet}"
    )


def build_chunks(df_clean: pd.DataFrame) -> list:
    chunks = []
    for _, row in df_clean.iterrows():
        chunks.append({
            "id": str(row["property_id"]),
            "embedding_text": row["search_text"],
            "display_text": build_display_text(row),
            "metadata": {
                "url": row.get("url", "") or "",
                "type": str(row["type"]),
                "city": row.get("city", "") or "",
                "district": row.get("district", "") or "",
                "compound": row.get("compound", "") or "",
                "price_egp": float(row["price_egp"]) if pd.notna(row["price_egp"]) else 0.0,
                "area_sqm": float(row["area_sqm"]) if pd.notna(row["area_sqm"]) else 0.0,
                "bedrooms_num": float(row["bedrooms_num"]) if pd.notna(row["bedrooms_num"]) else 0.0,
                "has_maid_room": bool(row["has_maid_room"]),
                "payment_method": str(row["payment_method"]),
            },
        })
    return chunks


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean = pd.read_csv(IN_PATH)
    chunks = build_chunks(df_clean)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Built {len(chunks)} chunks (1 chunk per listing)")
    print(f"Saved chunks -> {OUT_PATH}")


if __name__ == "__main__":
    main()
