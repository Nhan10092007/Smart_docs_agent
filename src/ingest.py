from dotenv import load_dotenv
from pathlib import Path
import shutil

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader

def run_ingest():
    load_dotenv()

    embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")
    splitter = RecursiveCharacterTextSplitter(chunk_size = 700, chunk_overlap = 100)
    
    docs_dir = Path("./docs")
    chunks_list = []

    for item in docs_dir.iterdir():
        if item.is_file():
            file_extension = item.suffix.lower()
            if file_extension == ".txt" or file_extension == ".md":
                docs = TextLoader(str(item), encoding = "utf-8").load()
            elif file_extension == ".pdf":
                docs = PyPDFLoader(str(item)).load()
            else:
                continue

            chunks = splitter.split_documents(docs)
            chunks_list.extend(chunks)

    if chunks_list == []:
        return
    
    existed_data = Path("./data/chroma_db")
    if existed_data.exists() and existed_data.is_dir():
        shutil.rmtree(existed_data)

    Chroma.from_documents(chunks_list, embedding = embeddings, persist_directory = "./data/chroma_db")

    

if __name__ == "__main__":
    run_ingest()