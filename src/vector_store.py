from langchain_community.vectorstores import FAISS
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_PATH = os.path.join(BASE_DIR, "faiss_index")

def create_vector_store(chunks, embeddings):
    return FAISS.from_documents(chunks, embeddings)

def save_vector_store(vector_db):
    vector_db.save_local(INDEX_PATH)

def load_vector_store(embeddings):
    return FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )