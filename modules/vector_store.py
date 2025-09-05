import os
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def build_vector_store(persist_directory: str = "chroma_store"):
    """
    Create or connect to a Chroma vector store.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorstore

def load_vector_store(persist_directory: str = "chroma_store"):
    """
    Load an existing Chroma vector store from disk.
    """
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"Chroma persist directory '{persist_directory}' not found. "
            "Run ingestion.py first to create it."
        )
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorstore
