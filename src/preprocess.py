import re
import json
import glob
import pandas as pd
from tqdm import tqdm

URL_PATTERN = r"http\S+|www\S+"
EMOJI_PATTERN = r"[^\w\s]"

def clean_text(text):
    text = re.sub(URL_PATTERN, "", text)
    text = re.sub(EMOJI_PATTERN, "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def load_jsonl(pattern):
    files = glob.glob(pattern)
    rows = []
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                try: rows.append(json.loads(line))
                except: continue
    return pd.DataFrame(rows)

def run_preprocessing(df, text_key, min_words, top_langs):
    tqdm.pandas()
    df[text_key] = df[text_key].astype(str)
    df["clean"] = df[text_key].progress_apply(clean_text)
    df = df[df["clean"].str.strip() != ""]
    df = df[df["clean"].str.split().str.len() >= min_words]
    if "language" in df.columns:
        df = df[df["language"].isin(top_langs)]
    return df.reset_index(drop=True)
