import streamlit as st

from src.loader import load_from_upload
from src.pipeline import RAGPipeline

st.set_page_config(page_title="PDF Q&A", layout="wide")
st.title("Ask a PDF")


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


pipeline = get_pipeline()

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is not None and st.button("Index this PDF"):
    with st.spinner("Reading and indexing..."):
        pages = load_from_upload(uploaded)
        count = pipeline.ingest_pages(pages)
    st.success(f"Indexed {len(pages)} pages into {count} chunks.")

question = st.text_input("Your question")

if question and st.button("Ask"):
    with st.spinner("Searching..."):
        answer = pipeline.ask(question)
    st.subheader("Answer")
    st.write(answer.text)
    st.subheader("Sources")
    for chunk, score in answer.sources:
        with st.expander(f"Page {chunk.page_number} — score {score:.3f}"):
            st.write(chunk.text)
