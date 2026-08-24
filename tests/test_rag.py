from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.retrieval_service import RetrievalService
from app.services.llm_service import LLMService


def main():

    print("Starting RAG system...")

    # 1. Initialize services
    embedding_service = EmbeddingService()

    vector_store = ChromaVectorStore()

    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store=vector_store
    )

    llm_service = LLMService(
        model_name="llama3.2:3b"
    )

    # 2. Get question
    question = input("\nAsk a question about the PDF: ")

    # 3. Retrieve relevant chunks
    results = retrieval_service.search(
        query=question,
        top_k=5
    )

    if not results:
        print("\nNo relevant information found.")
        return

    # 4. Build context
    context_parts = []

    for result in results:
        context_parts.append(result["text"])

    context = "\n\n".join(context_parts)

    # 5. Generate answer
    print("\nGenerating answer with Ollama...")

    answer = llm_service.generate_answer(
        question=question,
        context=context
    )

    # 6. Display answer
    print("\n" + "=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(answer)

    # 7. Display sources
    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)

    for index, result in enumerate(results, start=1):
        print(
            f"{index}. "
            f"{result['id']} "
            f"(distance: {result['distance']:.4f})"
        )


if __name__ == "__main__":
    main()