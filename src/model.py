import os
import numpy as np
import umap
import hdbscan
from tqdm import tqdm

def generate_embeddings(texts, model, results_dir, chunk_size):
    os.makedirs(f"{results_dir}/embeddings", exist_ok=True)
    for i in tqdm(range(0, len(texts), chunk_size)):
        path = f"{results_dir}/embeddings/emb_{i}.npy"
        if os.path.exists(path): continue
        chunk = texts[i:i+chunk_size]
        emb = model.encode(chunk, batch_size=128, convert_to_numpy=True)
        np.save(path, emb)

def fit_topic_model(embeddings, n_neighbors=15, n_components=5, min_cluster=100):
    # Dimensionality Reduction
    reducer = umap.UMAP(n_neighbors=n_neighbors, n_components=n_components, metric="cosine")
    reduced = reducer.fit_transform(embeddings)
    
    # Clustering
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster, metric="euclidean")
    labels = clusterer.fit_predict(reduced)
    return labels
