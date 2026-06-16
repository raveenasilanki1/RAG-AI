import streamlit as st

from src.embeddings import get_embeddings
from src.vector_store import load_vector_store
from src.llm import load_llm

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖"
)

st.title("🤖 RAG Chatbot")

@st.cache_resource
def initialize():

    embeddings = get_embeddings()

    db = load_vector_store(
        embeddings
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    llm = load_llm()

    return retriever, llm

retriever, llm = initialize()

question = st.text_input(
    "Ask Question"
)

if st.button("Submit"):

    docs = retriever.invoke(question)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    Answer the question using the context.

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    st.success(response.content)