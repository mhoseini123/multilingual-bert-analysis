# Multilingual Topic Modeling 

This repository contains the implementation of a **BERT-based topic modeling pipeline** used to analyze messages shared on online messaging platforms across multiple languages. The methodology follows the approach proposed by Angelov and leverages state-of-the-art transformer embeddings, dimensionality reduction, and density-based clustering.

# Methodology Overview
As detailed in our research paper, we analyze the content of messages shared within QAnon groups/channels using a multi-step NLP pipeline:

1.  **Preprocessing:** Removal of emojis, URLs, and messages shorter than 5 words.
2.  **Embedding:** We use a pre-trained multilingual BERT model (`distiluse-base-multilingual-cased`) to map documents from 50+ languages into a shared high-dimensional vector space.
3.  **Dimensionality Reduction:** Uniform Manifold Approximation and Projection (UMAP) is used to compress embeddings for efficient clustering.
4.  **Clustering:** HDBSCAN groups the reduced embeddings into distinct topics.
5.  **Optimization:** We train **five separate models** and select the one with the highest average **Coherence Score** at $N=10$ topics.

---

#  Project Structure
```text
├── data/               # (Gitignored) Raw JSONL message files
├── results/            # (Gitignored) Generated embeddings and model checkpoints
├── src/
│   ├── preprocess.py   # Text cleaning and language filtering
│   ├── model.py        # UMAP, HDBSCAN, and Centroid calculation logic
│   └── evaluate.py     # Coherence score calculation (Cv)
├── main.py             # Main entry point for the "Best of 5" pipeline
└── requirements.txt    # Python dependencies
