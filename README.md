# Professional RAG System

A local Retrieval-Augmented Generation (RAG) system built with Python.

## Architecture

PDF
↓
Text Extraction
↓
Chunking
↓
Embeddings
↓
ChromaDB
↓
Semantic Retrieval
↓
Ollama
↓
Generated Answer

## Technologies

- Python
- PyMuPDF
- LangChain Text Splitters
- Sentence Transformers
- ChromaDB
- Ollama
- FastAPI

## Current Features

- PDF text extraction
- Text chunking
- Semantic embeddings
- Persistent ChromaDB vector storage
- Similarity-based retrieval
- Local LLM generation with Ollama

## Project Structure

```text
app/
├── services/
│   ├── pdf_service.py
│   ├── chunking_service.py
│   ├── embedding_service.py
│   ├── vector_store.py
│   ├── retrieval_service.py
│   └── llm_service.py

tests/
├── test_pdf.py
├── test_chunking.py
├── test_embeddings.py
├── test_vector_store.py
├── test_retrieval.py
└── test_rag.py

data/
├── uploads/
└── chroma/