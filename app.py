# app.py
import os
import uuid
import streamlit as st

from rag_utility import (
    process_document_to_chroma_db,
    answer_question,
    reset_vectorstore,
)

WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(WORKING_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

st.set_page_config(page_title="PDF → RAG (Gemini)", page_icon="📄")
st.title("📄 PDF Question Answering with Gemini RAG")

with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🧹 Reset Vector Store"):
        reset_vectorstore()
        st.success("Vector store reset. You can re-upload PDFs now.")

st.subheader("1) Upload a PDF")
uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

if uploaded_file is not None:
    # Save with a unique name to avoid collisions
    safe_name = f"{uuid.uuid4().hex}_{uploaded_file.name}"
    save_path = os.path.join(UPLOADS_DIR, safe_name)

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        num_pages, num_chunks = process_document_to_chroma_db(save_path)
        st.success(
            f"✅ Processed '{uploaded_file.name}' → pages: {num_pages}, chunks added: {num_chunks}"
        )
        st.info("You can upload more PDFs; they will be added to the same vector store.")
    except Exception as e:
        st.error(f"Failed to process the document: {e}")

st.subheader("2) Ask a question about the uploaded document(s)")
user_question = st.text_area("Your question", placeholder="e.g., What are the main conclusions?")

if st.button("Answer"):
    try:
        answer = answer_question(user_question)
        st.markdown("### 🤖 Gemini Response")
        st.write(answer)
    except Exception as e:
        st.error(f"Failed to answer: {e}")
