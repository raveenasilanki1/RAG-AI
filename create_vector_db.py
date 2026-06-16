from src.loader import load_pdf
from src.chunker import split_documents
from src.embeddings import get_embeddings
from src.vector_store import create_vector_store, save_vector_store

documents = load_pdf("data/chemistry.pdf")
chunks = split_documents(documents)
embeddings = get_embeddings()

vector_db = create_vector_store(chunks, embeddings)

save_vector_store(vector_db, "faiss_index")

print("FAISS Index Created Successfully")