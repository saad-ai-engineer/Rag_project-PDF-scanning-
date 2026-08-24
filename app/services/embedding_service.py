from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Converts text into numerical vector representations.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of text chunks.

        Args:
            texts: List of text chunks.

        Returns:
            List of embedding vectors.
        """

        if not texts:
            raise ValueError("Cannot generate embeddings from empty text.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings.tolist()