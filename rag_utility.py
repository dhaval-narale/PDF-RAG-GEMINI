# rag_utility.py
import os
import shutil
from typing import Tuple, List

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

from langchain_google_genai import ChatGoogleGenerativeAI


# ---------- Configuration & Globals ----------

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Create a .env file with GEMINI_API_KEY=<your_key> "
        "or export it in your environment."
    )

# Working directory is this repo folder (where app.py/rag_utility.py live)
WORKING_DIR = os.path.dirname(os.path.abspath(__file__))

# Where we persist the Chroma collection
PERSIST_DIR = os.path.join(WORKING_DIR, "doc_vectorstore")
COLLECTION_NAME = "pdf_rag_docs"

# Ensure folders exist
os.makedirs(PERSIST_DIR, exist_ok=True)
os.makedirs(os.path.join(WORKING_DIR, "uploads"), exist_ok=True)

# Embedding model (CPU-friendly and widely used)
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0,
)


# ---------- Internal Helpers ----------

def _resolve_path(file_path_or_name: str) -> str:
    """Return absolute path to the file, whether given a name or absolute path."""
    if os.path.isabs(file_path_or_name):
        return file_path_or_name
    return os.path.join(WORKING_DIR, file_path_or_name)


def _get_vectordb() -> Chroma:
    """Return a handle to the persistent Chroma collection."""
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding,
        collection_name=COLLECTION_NAME,
    )


# ---------- Public API ----------

def process_document_to_chroma_db(file_path_or_name: str) -> Tuple[int, int]:
    """
    Load the PDF, split into chunks, and add to persistent Chroma store.

    Returns:
        (num_pages, num_chunks_added)
    """
    pdf_path = _resolve_path(file_path_or_name)
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Use PyPDFLoader to avoid heavy dependencies (no unstructured/cv2 required)
    loader = PyPDFLoader(pdf_path)
    documents: List[Document] = loader.load()
    num_pages = len(documents)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )
    chunks: List[Document] = text_splitter.split_documents(documents)

    vectordb = _get_vectordb()
    # Add (upsert) new chunks
    if chunks:
        vectordb.add_documents(chunks)

    # NOTE: No vectordb.persist() here — persistence is automatic via persist_directory
    return num_pages, len(chunks)


def answer_question(user_question: str, k: int = 3) -> str:
    """Run a similarity search and ask Gemini to answer with the retrieved context."""
    user_question = (user_question or "").strip()
    if not user_question:
        return "Please enter a question."

    vectordb = _get_vectordb()

    # Try retrieving context
    docs = vectordb.similarity_search(user_question, k=k)
    if not docs:
        return (
            "I couldn't find any context yet. "
            "Please upload and process a PDF first."
        )

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""Answer the question based on the provided context.

Context:
{context}

Question: {user_question}

Answer:"""

    response = llm.invoke(prompt)
    return response.content


def reset_vectorstore() -> None:
    """Delete the persistent vector store (useful for a clean rebuild)."""
    shutil.rmtree(PERSIST_DIR, ignore_errors=True)
    os.makedirs(PERSIST_DIR, exist_ok=True)
