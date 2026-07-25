"""
Stage 7: Prompting + Generation
----------------------------------
Builds the final prompt from a query + retrieved context, and calls an
LLM through the OpenRouter API to generate the answer.

OPENROUTER_API_KEY / OPENROUTER_MODEL are read from environment
variables by default. streamlit_app.py overrides these from Streamlit
secrets when deployed (see project instructions) - never hardcode the
real key here.
"""

import os
from dotenv import load_dotenv
load_dotenv()
import requests

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def build_prompt(query: str, context_text: str) -> str:
    return f"""You are a helpful, honest real estate assistant for the Egyptian market.

Answer using only the provided listings below.

Rules:
1. Do not invent listings, prices, or features that are not in the context.
2. If none of the listings are a good match, say so clearly and explain what's missing.
3. Recommend the best-matching listing(s) and briefly explain why each one was selected.
4. Reference listings by their [Source N] number.

Question:
{query}

Listings:
{context_text}
"""


def call_llm(prompt: str) -> str:
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Set it as an environment variable locally, "
            "or add it to Streamlit secrets when deployed."
        )

    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    if response.status_code != 200:
        print(response.text)
        response.raise_for_status()
        
    data = response.json()
    return data["choices"][0]["message"]["content"]


def generate_answer(query: str, context_text: str) -> str:
    prompt = build_prompt(query, context_text)
    return call_llm(prompt)


if __name__ == "__main__":
    demo_query = "furnished apartment in New Cairo under 4 million with 3 bedrooms"
    demo_context = "[Source 1] Apartment in Mivida, New Cairo\nPrice: 3,800,000 EGP..."
    print(build_prompt(demo_query, demo_context))
