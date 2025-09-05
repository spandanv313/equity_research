import pickle
import os
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from config import FAISS_STORE_PATH

def build_vector_store(docs):
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)
    save_vector_store(vectorstore)
    return vectorstore

def save_vector_store(vectorstore):
    with open(FAISS_STORE_PATH, "wb") as f:
        pickle.dump(vectorstore, f)

def load_vector_store():
    if os.path.exists(FAISS_STORE_PATH):
        with open(FAISS_STORE_PATH, "rb") as f:
            return pickle.load(f)
    return None