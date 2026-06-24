# AutoRAG

AutoRAG is a simple Retrieval-Augmented Generation (RAG) project that ingests PDF documents, splits them into chunks, generates embeddings with Azure OpenAI, stores them in ChromaDB, and answers questions using the retrieved context.

## Project Overview

This project demonstrates a basic end-to-end RAG pipeline:

1. Load a PDF from the data folder.
2. Split the document into smaller chunks.
3. Generate embeddings using Azure OpenAI.
4. Store vector embeddings in ChromaDB.
5. Retrieve relevant chunks and answer questions with an LLM.

## Folder Structure

- [ingestion.py](ingestion.py) – loads the PDF, creates embeddings, and stores them in ChromaDB.
- [retrieval.py](retrieval.py) – runs a sample similarity search against the vector database.
- [ragchat.py](ragchat.py) – provides a simple chat-style Q&A experience using the retrieved context.
- [requirements.txt](requirements.txt) – Python dependencies for the project.
- [data/](data) – contains the source PDF file.
- [chroma_db/](chroma_db) – persistent vector store created by ChromaDB.
- [.env.example](.env.example) – sample environment variables.

## Tech Stack

- Python
- LangChain
- ChromaDB
- Azure OpenAI
- pypdf
- python-dotenv

## Prerequisites

Before running the project, make sure you have:

- Python 3.9+ installed
- An Azure OpenAI resource with:
  - deployment for chat completions
  - deployment for embeddings
- Access to your Azure OpenAI endpoint and API key

## Environment Setup

1. Create a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a .env file based on [.env.example](.env.example):

   ```bash
   cp .env.example .env
   ```

4. Fill in the required Azure OpenAI values in [.env](.env):

   ```env
   AZURE_OPENAI_API_KEY=your_api_key
   AZURE_OPENAI_ENDPOINT=your_endpoint
   AZURE_OPENAI_DEPLOYMENT=your_chat_deployment
   AZURE_OPENAI_API_VERSION=your_api_version
   AZURE_OPENAI_EMBEDDING_DEPLOYMENT=your_embedding_deployment
   ```

## Prepare the Data

Place your PDF file in the data folder. The current project expects a file named:

- [data/car_details pdf.pdf](data/car_details%20pdf.pdf)

If your file has a different name, update the path in [ingestion.py](ingestion.py).

## Run the Project

### 1) Ingest and index the document

```bash
python ingestion.py
```

This script:
- loads the PDF
- splits it into chunks
- generates embeddings
- stores the vectors in ChromaDB

### 2) Run a sample retrieval test

```bash
python retrieval.py
```

This script performs a basic similarity search for a sample question.

### 3) Start the chat-based Q&A experience

```bash
python ragchat.py
```

You will be prompted to enter a question. The app will:
- search relevant chunks from ChromaDB
- build a prompt using that context
- generate an answer with Azure OpenAI

## Example Usage

Example prompt:

```text
What is the mileage of Hyundai Creta?
```

## Future Enhancements

Possible improvements for this project include:

- Support for multiple document formats such as TXT, DOCX, and Markdown
- A web interface using Streamlit or Flask
- Better chunking and reranking strategies for improved retrieval quality
- Hybrid search combining vector search and keyword search
- Conversation memory for multi-turn chat
- Logging, evaluation, and feedback tracking for RAG performance
- Docker support for easier deployment
- Authentication and user-specific document stores

## Notes

- The vector store is persisted in [chroma_db/](chroma_db).
- If you change the PDF or want to rebuild the index, run [ingestion.py](ingestion.py) again.
- Make sure your Azure OpenAI deployments are available and correctly configured before running the scripts.
