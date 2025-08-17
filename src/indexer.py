import faiss
import numpy as np
import pickle, os
from data_loader import load_txt_files
from embedder import embed_texts, normalize_embeddings

def build_index(data_folder="data", index_path="index.faiss", meta_path="meta.pkl"):
    docs = load_txt_files(data_folder)
    texts = [d["text"] for d in docs]
    ids = [d["id"] for d in docs]

    embs = embed_texts(texts)
    embs = normalize_embeddings(embs)   # unit vectors

    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)       # inner product on normalized vectors => cosine
    index.add(embs)                    # each row is a vector

    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump({"ids": ids, "texts": texts}, f)
    print(f"Saved index to {index_path} and metadata to {meta_path}.")

if __name__ == "__main__":
    build_index()
