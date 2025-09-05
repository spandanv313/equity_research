import os
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

def get_llm_response(query, retriever):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False
    )

    return qa.run(query)