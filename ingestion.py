from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

# =========================
# Load Environment Variables
# =========================

load_dotenv()

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
api_version = os.getenv("AZURE_OPENAI_API_VERSION")
deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

# =========================
# Debug Environment Variables
# =========================

print("\n===== ENV VARIABLES =====")
print("Endpoint:", endpoint)
print("API Version:", api_version)
print("Deployment:", deployment)
print("API Key Loaded:", "Yes" if api_key else "No")
print("=========================\n")

# =========================
# Loading Phase
# =========================

path = "data/car_details pdf.pdf"

loader = PyPDFLoader(path)

documents = loader.load()

print(f"Total Pages: {len(documents)}")

# =========================
# Chunking Phase
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Total Chunks: {len(chunks)}")

# =========================
# Embedding Phase
# =========================

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=endpoint,
    api_key=api_key,
    api_version=api_version,
    azure_deployment=deployment
)

texts = [chunk.page_content for chunk in chunks]

vectors = embeddings.embed_documents(texts)

print(f"Total Embeddings: {len(vectors)}")
print(f"Embedding Dimension: {len(vectors[0])}")

print("\nFirst 10 Values of First Embedding:\n")
print(vectors[0][:10])

# =========================
# ChromaDB Storage Phase
# =========================

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="car_details",
    persist_directory="./chroma_db"
)

print("\nData Stored Successfully in ChromaDB")

print("\nTotal Records in ChromaDB:")
print(vector_store._collection.count())