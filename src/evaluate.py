import pandas as pd
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary

def calculate_coherence(texts, labels, n_topics):
    df_temp = pd.DataFrame({"text": texts, "label": labels})
    topic_words = []
    
    # Extract top words per cluster as topic representation
    for i in range(n_topics):
        cluster_docs = df_temp[df_temp["label"] == i]["text"]
        if len(cluster_docs) > 0:
            words = " ".join(cluster_docs).split()
            top_words = pd.Series(words).value_counts().head(10).index.tolist()
            topic_words.append(top_words)
    
    tokenized_texts = [t.split() for t in texts]
    dictionary = Dictionary(tokenized_texts)
    cm = CoherenceModel(topics=topic_words, texts=tokenized_texts, 
                        dictionary=dictionary, coherence='c_v')
    return cm.get_coherence()
