"""Train the Streamlit app model for the Deep Learning Phase 2 project.

Model: logistic regression (class_weight='balanced', max_iter=1000) on
paraphrase-multilingual-MiniLM-L12-v2 embeddings of the HUMAN transcript
(`human_transcript` only — Muhammad's rule, 2026-12-06; teacher confirmed
human_transcript-only is allowed). The original Whisper `transcript` is
NEVER used as model input here.
Trained on human labels from episodes 0205 + 0206 + 0207 only.
Episode 0208 is the held-out test episode and is NEVER used here.

Saves model/model.npz with coef_, intercept_, classes_ and encoder name.
Run: HF_HUB_OFFLINE=1 ~/workspace/.phase2-verify-venv/bin/python train_model.py
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

DATA_DIR = os.path.expanduser("~/workspace/phase2-final/data")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TRAIN_EPISODES = ["0205", "0206", "0207"]


def main():
    frames = []
    for ep in TRAIN_EPISODES:
        df = pd.read_csv(os.path.join(DATA_DIR, f"{ep}.csv"))
        frames.append(df)
        print(f"{ep}: {len(df)} rows")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["human_transcript", "human_label"])
    df = df[df["human_transcript"].astype(str).str.strip() != ""]
    print(f"train rows after cleaning: {len(df)}")
    print("text column: human_transcript ONLY (Whisper transcript not used)")
    print("label counts:\n", df["human_label"].value_counts().to_string())

    print(f"loading encoder {ENCODER_NAME} ...")
    encoder = SentenceTransformer(ENCODER_NAME)
    texts = df["human_transcript"].astype(str).tolist()
    emb = encoder.encode(texts, batch_size=32, show_progress_bar=True)
    print("embeddings:", emb.shape)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    clf.fit(emb, df["human_label"].astype(str).values)
    print("classes:", list(clf.classes_))
    print("train accuracy:", clf.score(emb, df["human_label"].astype(str).values))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "model.npz")
    np.savez(out, coef_=clf.coef_, intercept_=clf.intercept_,
             classes_=np.array(clf.classes_, dtype=object),
             encoder=np.array(ENCODER_NAME))
    print(f"saved {out} ({os.path.getsize(out)} bytes)")


if __name__ == "__main__":
    main()
