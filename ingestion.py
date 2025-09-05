import datetime
import time
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import pandas as pd
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.docstore.document import Document
from modules.vector_store import build_vector_store


headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/102.0.0.0 Safari/537.36'
}


def scrape_economic_times(start: int = 44562, end: int = 44565):
    """Scrape headlines from Economic Times archives between start and end."""
    news_items = {"date": [], "links": [], "headlines": []}

    for dt in tqdm(range(start, end + 1)):
        date = datetime.datetime.fromordinal(
            datetime.datetime(1900, 1, 1).toordinal() + dt - 2
        )
        year, month = date.year, date.month

        url = (
            f"https://economictimes.indiatimes.com/archivelist/"
            f"year-{year},month-{month},starttime-{dt}.cms"
        )
        try:
            print(f"Scraping: {url}")
            doc = requests.get(url, headers=headers).text
            bsObj = BeautifulSoup(doc, "html.parser")
            contents = bsObj.findAll("ul", attrs={"class": "content"})

            for content in contents:
                links = content.findAll("a")
                for link in links:
                    news_url = "https://economictimes.indiatimes.com" + link.get("href")
                    news_items["date"].append(date)
                    news_items["links"].append(news_url)
                    news_items["headlines"].append(link.text.strip())

            time.sleep(2)  # be polite to server
        except Exception as e:
            print(f"⚠️ Failed on {url}: {e}")
            continue

    return pd.DataFrame(news_items)


def ingest(df: pd.DataFrame, persist_directory="chroma_store"):
    """Convert scraped dataframe into documents and store in ChromaDB."""
    os.makedirs(persist_directory, exist_ok=True)  # ensure dir exists

    docs = []
    for _, row in df.iterrows():
        content = f"{row['headlines']} ({row['date']})"
        metadata = {"source": row["links"], "date": str(row["date"])}
        docs.append(Document(page_content=content, metadata=metadata))

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = text_splitter.split_documents(docs)

    vectorstore = build_vector_store(persist_directory=persist_directory)
    if documents:
        vectorstore.add_documents(documents)
    vectorstore.persist()

    print(f"✅ Ingested {len(documents)} documents into {persist_directory}")


if __name__ == "__main__":
    df = scrape_economic_times(start=44562, end=44565)  # small window for test
    print("Scraped shape:", df.shape)
    ingest(df)