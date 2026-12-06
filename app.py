"""Streamlit app — Deep Learning Phase 2: emotion prediction for Urdu podcast clips.

Model: logistic regression (class_weight='balanced') on
paraphrase-multilingual-MiniLM-L12-v2 embeddings of the HUMAN transcript
(`human_transcript` only — Muhammad's rule, 2026-12-06; teacher confirmed
human_transcript-only is allowed). The original Whisper `transcript` was
never used to train this model.
Trained on human labels from 3 episodes (0205, 0206, 0207) of the
591-clip project dataset. Episode 0208 was held out for testing.
Upload a CSV with at least the columns `start_s` and a text column —
`human_transcript` (preferred) or `transcript` (accepted for the PDF
Task 5 check, which names `start_s` + `transcript`) — and the app
predicts one emotion per clip.

Run locally:  streamlit run app.py
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "model.npz"
ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Text column: prefer human_transcript (what the model was trained on);
# accept transcript as a fallback so the PDF Task 5 check
# (start_s + transcript) still works.
TEXT_COLUMNS = ["human_transcript", "transcript"]
REQUIRED_COLUMNS = ["start_s"]

EMOTIONS = ["sad", "happy", "disgust", "surprise", "fear", "anger",
            "contempt", "sarcastic", "neutral", "excited", "sympathetic",
            "hopeful"]
EMOTION_COLORS = {
    "sad": "#3b82f6", "happy": "#f59e0b", "disgust": "#65a30d",
    "surprise": "#a855f7", "fear": "#64748b", "anger": "#dc2626",
    "contempt": "#78716c", "sarcastic": "#ec4899", "neutral": "#94a3b8",
    "excited": "#f97316", "sympathetic": "#14b8a6", "hopeful": "#22c55e",
}


@st.cache_resource
def load_model():
    """Load the sentence encoder and the trained logistic regression once."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Run train_model.py first.")
    data = np.load(MODEL_PATH, allow_pickle=True)
    encoder = SentenceTransformer(str(data["encoder"]))
    clf = LogisticRegression()
    clf.coef_ = data["coef_"]
    clf.intercept_ = data["intercept_"]
    clf.classes_ = data["classes_"]
    clf.n_features_in_ = clf.coef_.shape[1]
    return encoder, clf


def predict_emotions(texts, progress=None):
    """Encode transcripts and predict one emotion per clip.

    Returns a list of predicted emotion labels, same order as `texts`.
    """
    encoder, clf = load_model()
    if progress is not None:
        progress.progress(10, text="Encoding transcripts…")
    emb = encoder.encode(list(texts), batch_size=32, show_progress_bar=False)
    if progress is not None:
        progress.progress(80, text="Predicting emotions…")
    preds = clf.predict(emb)
    if progress is not None:
        progress.progress(100, text="Done.")
    return [str(p) for p in preds]


def text_column(df):
    """Return the text column to use: human_transcript if present, else transcript."""
    for c in TEXT_COLUMNS:
        if c in df.columns:
            return c
    return None


def check_columns(df):
    """Return the list of required columns missing from `df`.

    Requires `start_s` plus at least one text column
    (`human_transcript` or `transcript`).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if text_column(df) is None:
        missing.append("human_transcript or transcript")
    return missing


def trend_figure(df):
    """5-minute-bin emotion-share (stacked bars, share of clips per bin)."""
    d = df.copy()
    d["bin_min"] = (d["start_s"] // 300 * 5).astype(int)
    counts = (d.groupby(["bin_min", "predicted_emotion"]).size()
              .unstack(fill_value=0))
    for e in EMOTIONS:
        if e not in counts.columns:
            counts[e] = 0
    counts = counts[EMOTIONS]
    share = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bottom = np.zeros(len(share))
    for e in EMOTIONS:
        vals = share[e].values
        if vals.sum() == 0:
            continue
        ax.bar(share.index, vals, bottom=bottom, width=4.2,
               color=EMOTION_COLORS[e], label=e)
        bottom += vals
    ax.set_xlabel("Time into episode (minutes, 5-min bins)")
    ax.set_ylabel("Share of clips in bin")
    ax.set_title("Emotion share over time (5-minute bins)")
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return fig


def timeline_figure(df):
    """Per-clip timeline: clip index vs start time, coloured by emotion."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for e in EMOTIONS:
        sub = df[df["predicted_emotion"] == e]
        if sub.empty:
            continue
        ax.scatter(sub["start_s"], np.arange(len(df))[sub.index],
                   c=EMOTION_COLORS[e], label=e, s=28, alpha=0.85)
    ax.set_xlabel("Start time (seconds)")
    ax.set_ylabel("Clip index")
    ax.set_title("Per-clip emotion timeline")
    ax.legend(ncol=4, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="StudyQue — Podcast Emotion Predictor",
                       layout="wide")
    st.title("🎙️ Urdu Podcast Emotion Predictor")
    st.markdown(
        "**Deep Learning — Phase 2 (Task 5).** Upload a CSV of podcast clips "
        "and the app predicts one emotion per clip.\n\n"
        "Model: logistic regression on multilingual MiniLM embeddings of the "
        "**human transcript (`human_transcript` only)**, trained on **human "
        "labels from 3 episodes (0205, 0206, 0207)** of the 591-clip project "
        "dataset. Episode 0208 was held out as the test episode and was "
        "never used in training. Predictions are text-only (no audio "
        "features) and reflect the majority patterns in those 3 episodes — "
        "treat them as a baseline, not ground truth."
    )

    uploaded = st.file_uploader(
        "Upload a clips CSV (needs at least the columns `start_s` and "
        "`human_transcript` — or `transcript`)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to get started. Example columns: "
                "`start_s`, `end_s`, `human_transcript`.")
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return

    missing = check_columns(df)
    if missing:
        st.error(
            "Missing required column(s): " + ", ".join(f"`{c}`" for c in missing)
            + ". Your CSV must contain at least `start_s` and "
            "`human_transcript` (or `transcript`).")
        return

    text_col = text_column(df)
    if text_col != "human_transcript":
        st.warning(
            "Using `transcript` (Whisper) as the text column — the model was "
            "trained on `human_transcript`, so predictions may differ slightly "
            "from a human-transcript upload.")
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    df = df[df[text_col].str.strip() != ""].reset_index(drop=True)
    if df.empty:
        st.error(f"No clips with a non-empty `{text_col}` found in the CSV.")
        return

    st.write(f"**{len(df)} clips** to predict (text column: `{text_col}`).")
    progress = st.progress(0, text="Loading model…")
    try:
        preds = predict_emotions(df[text_col].tolist(), progress=progress)
    except Exception as exc:
        progress.empty()
        st.error(f"Prediction failed: {exc}")
        return
    progress.empty()
    df["predicted_emotion"] = preds

    st.subheader("Predicted emotions")
    st.dataframe(df[["start_s", text_col, "predicted_emotion"]],
                 use_container_width=True)
    st.download_button(
        "Download predictions as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_emotions.csv",
        mime="text/csv",
    )

    st.subheader("Emotion distribution")
    st.bar_chart(df["predicted_emotion"].value_counts())

    st.subheader("Emotion share over time (5-minute bins)")
    st.pyplot(trend_figure(df))

    st.subheader("Per-clip emotion timeline")
    st.pyplot(timeline_figure(df))


if __name__ == "__main__":
    main()
