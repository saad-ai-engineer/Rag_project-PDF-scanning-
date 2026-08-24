from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.retrieval_service import RetrievalService


def main():

    # Load existing services
    embedding_service = EmbeddingService()

    vector_store = ChromaVectorStore()

    # Create retrieval service
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    # Ask a question
    query = input("\nEnter your question: ")

    # Retrieve relevant chunks
    results = retrieval_service.search(
        query=query,
        top_k=5
    )

    print("\n" + "=" * 70)
    print("RETRIEVED CHUNKS")
    print("=" * 70)

    for index, result in enumerate(results, start=1):

        print(f"\nRESULT {index}")
        print("-" * 70)

        print(f"Chunk ID: {result['id']}")
        print(f"Distance: {result['distance']}")
        print(f"Metadata: {result['metadata']}")

        print("\nText:")
        print(result["text"])


if __name__ == "__main__":
    main()