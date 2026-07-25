"""
Streamlit UI
--------------
Ties stage 6 (retrieval) and stage 7 (prompting/generation) together
into a simple RAG assistant for Egyptian real estate listings.

Run locally:
    streamlit run streamlit_app.py

Deployment:
    In Streamlit Cloud, open your app -> Manage app -> Secrets, and add:

        OPENROUTER_API_KEY = "your_openrouter_key_here"
        OPENROUTER_MODEL = "openai/gpt-4o-mini"
"""

import importlib

import streamlit as st

# Files 06 and 07 start with a digit, so a normal `import` statement
# can't reference them directly - importlib loads them by filename instead.
retrieve_context = importlib.import_module("06_retrieve_context").retrieve_context
prompting = importlib.import_module("07_prompting")

# Prefer Streamlit secrets (deployment); fall back to local env vars already
# read by 07_prompting.py when secrets aren't available (e.g. local dev).
try:
    if not prompting.OPENROUTER_API_KEY:
        prompting.OPENROUTER_API_KEY = st.secrets.get("OPENROUTER_API_KEY", "")
    prompting.OPENROUTER_MODEL = st.secrets.get("OPENROUTER_MODEL", prompting.OPENROUTER_MODEL)
except Exception:
    pass

st.set_page_config(page_title="Egypt Real Estate Assistant", page_icon="🏠")
st.title("🏠 Egypt Real Estate RAG Assistant")
st.caption("Ask about apartments, villas, and chalets from the listings dataset.")

k = st.sidebar.slider("Listings to retrieve (k)", min_value=1, max_value=10, value=5)

query = st.text_input(
    "What are you looking for?",
    placeholder="e.g. 3 bedroom apartment in New Cairo under 4 million with a maid room",
)

if st.button("Search", type="primary") and query.strip():
    with st.spinner("Retrieving matching listings..."):
        package = retrieve_context(query, k=k)

    if not package["sources"]:
        st.warning("No matching listings found.")
    else:
        with st.spinner("Generating answer..."):
            answer = None
            try:
                answer = prompting.generate_answer(query, package["context_text"])
            except RuntimeError as e:
                st.error(str(e))

        if answer:
            st.markdown("### Answer")
            st.write(answer)

            st.markdown("### Sources")
            for src in package["sources"]:
                label = f"[Source {src['source_number']}] {src['type']} in {src.get('district') or src.get('city')}"
                with st.expander(label):
                    st.json(src)
