from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import split_text_into_chunks
from app.services.embedding_service import EmbeddingService


PDF_PATH = "data/uploads/test.pdf"


def main():
    # Step 1: Extract PDF text
    text = extract_text_from_pdf(PDF_PATH)

    print(f"Characters extracted: {len(text)}")

    # Step 2: Create chunks
    chunks = split_text_into_chunks(
        text,
        chunk_size=500,
        chunk_overlap=50
    )

    print(f"Chunks created: {len(chunks)}")

    # Step 3: Load embedding model
    embedding_service = EmbeddingService()

    # Step 4: Generate embeddings
    embeddings = embedding_service.generate_embeddings(chunks)

    print(f"Embeddings generated: {len(embeddings)}")

    # Check the first embedding
    if embeddings:
        print(f"Vector dimensions: {len(embeddings[0])}")

        print("\nFirst 10 values of first vector:")
        print(embeddings[0][:10])


if __name__ == "__main__":
    main()