import faiss
import numpy as np

class VectorStore:
    def __init__(self, embedding_dim: int):
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.paragraphs = []

    def add(self, embeddings: np.ndarray, paragraphs: list[str]):
        self.index.add(embeddings)
        self.paragraphs.extend(paragraphs)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[str]:
        """
        Returns the top_k most similar paragraphs for a query.
        """
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for idx_list in indices:
            for i in idx_list:
                if i < len(self.paragraphs):
                    results.append(self.paragraphs[i])
        return results
