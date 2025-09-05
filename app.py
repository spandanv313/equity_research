# import streamlit as st
# from modules.vector_store import load_vector_store
# from modules.llm import get_llm_response

# st.set_page_config(page_title="RockyBot: Equity Research Tool", layout="wide")
# st.title("📈 RockyBot: Equity Research Tool (with Chroma)")

# query = st.text_input("Ask a question:")

# if query:
#     try:
#         vectorstore = load_vector_store()
#         retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
#         response = get_llm_response(query, retriever)
#         st.subheader("Answer")
#         st.write(response)
#     except FileNotFoundError as e:
#         st.error(str(e))

import streamlit as st
from modules.vector_store import build_vector_store
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os


# Path to Chroma directory
PERSIST_DIR = "chroma_store"


def process_urls(urls, persist_dir=PERSIST_DIR):
    """Scrape given URLs, split into chunks, and save in vector DB."""
    loader = WebBaseLoader(urls)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = text_splitter.split_documents(docs)

    vectorstore = build_vector_store(persist_directory=persist_dir)
    vectorstore.add_documents(documents)
    vectorstore.persist()
    return len(documents)


def get_qa_chain(persist_dir=PERSIST_DIR):
    """Return a QA chain using Chroma retriever + LLM."""
    vectorstore = build_vector_store(persist_directory=persist_dir)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
    )


# ----------- UI -----------
st.set_page_config(page_title="News Research Tool", page_icon="📈")

st.sidebar.header("News Article URLs")
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    if url:
        urls.append(url)

if st.sidebar.button("Process URLs"):
    if urls:
        n_docs = process_urls(urls)
        st.sidebar.success(f"✅ {n_docs} chunks added to database")
    else:
        st.sidebar.warning("⚠️ Please enter at least one URL")


st.title("News Research Tool 📈")

question = st.text_input("Question:")

if question:
    if not os.path.exists(PERSIST_DIR):
        st.error("Chroma database not found. Please process URLs first.")
    else:
        qa_chain = get_qa_chain()
        result = qa_chain.invoke({"query": question})

        st.subheader("Answer")
        st.write(result["result"])

        st.subheader("Sources:")
        for doc in result["source_documents"]:
            st.markdown(f"- {doc.metadata.get('source')}")