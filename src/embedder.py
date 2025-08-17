from sentence_transformers import SentenceTransformer
import numpy as np

# small, fast model
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_texts(texts):
    """Return numpy array (n_samples, dim) as float32"""
    model = get_model()
    embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return embs.astype("float32")

def normalize_embeddings(embs):
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms==0] = 1e-9
    return embs / norms
