from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore


class RetrievalService:
    """
    Retrieves the most relevant document chunks
    from ChromaDB for a user query.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:
        """
        Search ChromaDB for chunks relevant to the query.

        Args:
            query: User's question.
            top_k: Number of chunks to retrieve.

        Returns:
            List of retrieved chunks with metadata and distance.
        """

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # Convert the user's question into an embedding
        query_embedding = self.embedding_service.generate_embeddings(
            [query]
        )[0]

        # Search ChromaDB
        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        retrieved_chunks = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for document, metadata, distance, chunk_id in zip(
            documents,
            metadatas,
            distances,
            ids
        ):
            retrieved_chunks.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "metadata": metadata,
                    "distance": distance
                }
            )

        return retrieved_chunks