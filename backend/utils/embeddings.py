from sentence_transformers import SentenceTransformer
import numpy as np

# Initialize a sentence embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def embed_paragraphs(paragraphs: list[str]) -> np.ndarray:
    """
    Generate embeddings for a list of paragraphs.
    Returns a numpy array of shape (num_paragraphs, embedding_dim)
    """
    return embedder.encode(paragraphs, convert_to_numpy=True, show_progress_bar=True)
