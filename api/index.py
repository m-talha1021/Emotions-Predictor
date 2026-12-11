"""Urdu Podcast Emotion Predictor — Flask version for Vercel.

Same model as the Streamlit app: paraphrase-multilingual-MiniLM-L12-v2
embeddings (ONNX int8) + logistic regression trained on human_transcript.
The ONNX model is too big for git, so it is downloaded at build time into
api/model/ (see build_model.py). Tokenizer + classifier weights ship in git.
"""
import base64
import csv
import io
import json
import os
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
ONNX_PATH = MODEL_DIR / "model-int8.onnx"

EMOTIONS = ["sad", "happy", "disgust", "surprise", "fear", "anger",
            "contempt", "sarcastic", "neutral", "excited", "sympathetic",
            "hopeful"]
EMOTION_COLORS = {
    "sad": "#3b82f6", "happy": "#f59e0b", "disgust": "#65a30d",
    "surprise": "#a855f7", "fear": "#64748b", "anger": "#dc2626",
    "contempt": "#78716c", "sarcastic": "#ec4899", "neutral": "#94a3b8",
    "excited": "#f97316", "sympathetic": "#14b8a6", "hopeful": "#22c55e",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB uploads

_state = {}


def _load():
    """Load tokenizer, ONNX session and classifier once per instance."""
    if "ready" in _state:
        return
    import onnxruntime as ort
    from tokenizers import Tokenizer

    if not ONNX_PATH.exists():
        raise FileNotFoundError(
            f"ONNX model not found at {ONNX_PATH}. "
            "It is downloaded at build time (see build_model.py).")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    sess = ort.InferenceSession(
        str(ONNX_PATH), providers=["CPUExecutionProvider"])
    d = json.load(open(str(MODEL_DIR / "model.json")))
    _state.update(
        tok=tok, sess=sess,
        coef=np.array(d["coef"], dtype=np.float64),
        inter=np.array(d["intercept"], dtype=np.float64),
        classes=[str(c) for c in d["classes"]],
        ready=True)


def _embed(texts):
    """Mean-pooled MiniLM embeddings via ONNX (matches SentenceTransformer)."""
    tok, sess = _state["tok"], _state["sess"]
    encs = [tok.encode(t) for t in texts]
    maxlen = max(len(e.ids) for e in encs) if encs else 1
    maxlen = max(maxlen, 1)
    ids = np.array([e.ids + [0] * (maxlen - len(e.ids)) for e in encs],
                   dtype=np.int64)
    attn = np.array(
        [e.attention_mask + [0] * (maxlen - len(e.attention_mask))
         for e in encs], dtype=np.int64)
    zeros = np.zeros_like(ids)
    hidden = sess.run(
        None,
        {"input_ids": ids, "attention_mask": attn,
         "token_type_ids": zeros})[0]
    mask = attn[..., None].astype(np.float32)
    summed = (hidden * mask).sum(axis=1)
    counts = mask.sum(axis=1).clip(min=1e-9)
    return summed / counts


def _predict(texts):
    emb = _embed(texts)
    logits = emb @ _state["coef"].T + _state["inter"]
    idx = logits.argmax(axis=1)
    return [_state["classes"][int(i)] for i in idx]


def _read_csv(file_storage):
    """Parse one uploaded CSV. Returns (rows, error)."""
    name = file_storage.filename or "upload.csv"
    try:
        raw = file_storage.read()
        text = raw.decode("utf-8-sig", errors="replace")
    except Exception as exc:
        return None, f"Could not read `{name}`: {exc}"
    try:
        reader = csv.DictReader(io.StringIO(text))
        fields = reader.fieldnames or []
    except Exception as exc:
        return None, f"Could not parse `{name}`: {exc}"
    text_col = None
    for c in ("human_transcript", "transcript"):
        if c in fields:
            text_col = c
            break
    if text_col is None:
        return None, (f"`{name}`: missing a transcript column. "
                      "Each CSV needs `human_transcript` (or `transcript`).")
    if "start_s" not in fields:
        return None, (f"`{name}`: missing required column `start_s`.")
    rows = []
    for r in reader:
        t = (r.get(text_col) or "").strip()
        if not t:
            continue
        try:
            start = float(r.get("start_s") or 0)
        except ValueError:
            start = 0.0
        rows.append({"start_s": start, "text": t, "source": name})
    if not rows:
        return None, f"`{name}`: no clips with a non-empty transcript found."
    warn = None
    if text_col != "human_transcript":
        warn = (f"`{name}` uses `transcript` (Whisper) — the model was "
                "trained on `human_transcript`, so predictions may differ "
                "slightly from a human-transcript upload.")
    return (rows, text_col, warn), None


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        _load()
    except Exception as exc:
        return render_template("index.html", error=f"Model failed to load: {exc}"), 500

    # Single-text quick prediction.
    single = (request.form.get("text") or "").strip()
    files = request.files.getlist("csv")
    files = [f for f in files if f and f.filename]

    if single and not files:
        try:
            pred = _predict([single])[0]
        except Exception as exc:
            return render_template("index.html", error=f"Prediction failed: {exc}"), 500
        color = EMOTION_COLORS.get(pred, "#4f46e5")
        return render_template("results.html", single=single,
                               pred=pred, color=color)

    if not files:
        return render_template(
            "index.html",
            error="Upload at least one clips CSV, or type a line to predict."), 400

    all_rows, warnings, text_cols = [], [], []
    for f in files:
        parsed, err = _read_csv(f)
        if err:
            return render_template("index.html", error=err), 400
        rows, text_col, warn = parsed
        all_rows.extend(rows)
        text_cols.append(text_col)
        if warn:
            warnings.append(warn)

    texts = [r["text"] for r in all_rows]
    try:
        preds = _predict(texts)
    except Exception as exc:
        return render_template("index.html", error=f"Prediction failed: {exc}"), 500
    for r, p in zip(all_rows, preds):
        r["emotion"] = p

    counts = {}
    for p in preds:
        counts[p] = counts.get(p, 0) + 1
    top = max(counts, key=counts.get)
    top_share = counts[top] / len(preds) * 100
    dist = sorted(counts.items(), key=lambda kv: -kv[1])

    # Results CSV for download (base64 data URI, no server state needed).
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["start_s", "transcript", "predicted_emotion", "source_file"])
    for r in all_rows:
        w.writerow([r["start_s"], r["text"], r["emotion"], r["source"]])
    csv_b64 = base64.b64encode(buf.getvalue().encode("utf-8")).decode("ascii")

    return render_template(
        "results.html", rows=all_rows, total=len(all_rows),
        top=top, top_color=EMOTION_COLORS.get(top, "#4f46e5"),
        top_share=round(top_share, 1), dist=dist,
        colors=EMOTION_COLORS, warnings=warnings,
        text_col=text_cols[0] if len(set(text_cols)) == 1 else "mixed",
        csv_b64=csv_b64, shown=min(len(all_rows), 100))


if __name__ == "__main__":
    app.run(debug=True)
