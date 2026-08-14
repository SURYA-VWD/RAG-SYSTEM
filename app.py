import streamlit as st
from src.config import settings
from src.loader import load_from_upload
from src.pipeline import RAGPipeline

st.set_page_config(page_title="Copilot RAG Platform — Gemini Edition", page_icon="✨", layout="wide")


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


pipeline = get_pipeline()

# Sidebar Setup
with st.sidebar:
    st.title("✨ Copilot RAG Engine")
    st.caption("Intelligent PDF Knowledge Base & Q&A (Gemini & OpenAI)")

    st.subheader("🔑 API Key Configuration")
    gemini_input = st.text_input(
        "Google Gemini API Key",
        value=settings.gemini_api_key,
        type="password",
        help="Get your free Gemini API key from https://aistudio.google.com/",
    )
    if gemini_input:
        settings.gemini_api_key = gemini_input
        settings.openai_api_key = gemini_input
        settings.require_key()

    st.divider()

    st.subheader("1. Ingest Knowledge")
    uploaded = st.file_uploader("Upload PDF Document", type="pdf")

    if uploaded is not None and st.button("Index PDF Document", use_container_width=True):
        with st.spinner("Processing PDF, extracting pages & embedding chunks..."):
            pages = load_from_upload(uploaded)
            count = pipeline.ingest_pages(pages)
        st.success(f"Indexed **{uploaded.name}** into {count} chunks!")

    st.divider()

    st.subheader("2. Indexed Knowledge Base")
    docs = pipeline.get_documents()
    if not docs:
        st.info("No PDF documents currently indexed.")
    else:
        for d in docs:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"📄 **{d['doc_name']}**")
                st.caption(f"{d['page_count']} pages • {d['chunk_count']} chunks")
            with col2:
                if st.button("🗑️", key=f"del_{d['doc_name']}", help="Delete Document"):
                    pipeline.delete_document(d['doc_name'])
                    st.rerun()

    st.divider()

    st.subheader("3. Pipeline Settings")
    top_k = st.slider("Top-K Sources", min_value=1, max_value=10, value=4)
    model_choice = st.selectbox(
        "LLM Model",
        [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gpt-4o-mini",
            "gpt-4o",
        ],
        index=0 if settings.gemini_api_key else 3,
    )
    use_hybrid = st.checkbox("Enable Hybrid Search (BM25 + Vector RRF)", value=True)

# Main Section
st.title("Copilot PDF Q&A Platform")
st.markdown("Ask natural language questions against your uploaded PDF documentation with exact page citations.")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching document context & generating response..."):
            answer = pipeline.ask(
                question=prompt,
                k=top_k,
                model=model_choice,
                use_hybrid=use_hybrid,
                history=[m for m in st.session_state.messages if m["role"] in ("user", "assistant")],
            )

        st.markdown(answer.text)

        # Sources Expander
        if answer.sources:
            with st.expander("📚 View Retrieved Source Citations"):
                for chunk, score in answer.sources:
                    doc_name = getattr(chunk, "doc_name", "document.pdf")
                    st.markdown(f"**Doc:** `{doc_name}` | **Page:** `{chunk.page_number}` | **Relevance Score:** `{score:.3f}`")
                    st.info(chunk.text)

    # Store assistant response
    st.session_state.messages.append({"role": "assistant", "content": answer.text})

