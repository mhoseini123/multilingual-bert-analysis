from src.preprocess import load_jsonl, run_preprocessing
from src.model import generate_embeddings, fit_topic_model
from src.evaluate import calculate_coherence
from sentence_transformers import SentenceTransformer
import numpy as np

# Config
DATA_PATH = "data/*.jsonl"
TOP_LANGS = ["en", "de", "fr", "es", "it", "pt"]
RESULTS_DIR = "results"

def main():
    # 1. Pipeline Start
    df = load_jsonl(DATA_PATH)
    df = run_preprocessing(df, "message", 5, TOP_LANGS)
    
    # 2. Embeddings
    model = SentenceTransformer("distiluse-base-multilingual-cased")
    generate_embeddings(df["clean"].tolist(), model, RESULTS_DIR, 50000)
    
    # 3. Iterative Selection (Best of 5)
    # Loading first chunk for demonstration
    embeddings = np.load("results/embeddings/emb_0.npy") 
    
    best_score = -1
    for run in range(5):
        labels = fit_topic_model(embeddings)
        for n in [10, 15, 20]:
            score = calculate_coherence(df["clean"].values[:len(embeddings)], labels, n)
            print(f"Run {run+1}, N={n}: Coherence = {score:.4f}")
            if score > best_score:
                best_score = score
                
    print(f"Pipeline complete. Best Coherence: {best_score}")

if __name__ == "__main__":
    main()
