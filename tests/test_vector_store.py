from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import split_text_into_chunks
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore


PDF_PATH = "data/uploads/test.pdf"


def main():

    # 1. Extract text
    print("Extracting PDF text...")

    text = extract_text_from_pdf(PDF_PATH)

    print(f"Characters extracted: {len(text)}")

    # 2. Chunk text
    print("\nCreating chunks...")

    chunks = split_text_into_chunks(
        text,
        chunk_size=500,
        chunk_overlap=50
    )

    print(f"Chunks created: {len(chunks)}")

    # 3. Generate embeddings
    print("\nGenerating embeddings...")

    embedding_service = EmbeddingService()

    embeddings = embedding_service.generate_embeddings(chunks)

    print(f"Embeddings generated: {len(embeddings)}")

    # 4. Store in ChromaDB
    print("\nStoring in ChromaDB...")

    vector_store = ChromaVectorStore()

    vector_store.add_documents(
        chunks=chunks,
        embeddings=embeddings,
        document_id="test_document"
    )

    # 5. Verify
    print("\n" + "=" * 60)
    print("CHROMADB STORAGE SUCCESSFUL")
    print("=" * 60)

    print(f"Total chunks in database: {vector_store.count()}")


if __name__ == "__main__":
    main()