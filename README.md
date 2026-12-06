# Urdu Podcast Emotion Predictor — Deep Learning Phase 2 (Task 5)

Streamlit app that predicts one emotion per podcast clip from its transcript.

## Model

- **Training text: `human_transcript` ONLY** (Muhammad's rule, 2026-12-06;
  teacher confirmed human_transcript-only is allowed). The model was
  retrained on 2026-12-06 on human-transcript embeddings only — the original
  Whisper `transcript` is never used as model input in training.
- **Upload column:** the app prefers `human_transcript` if present, and
  accepts `transcript` as a fallback (so the PDF Task 5 check — CSV with
  `start_s` + `transcript` — still works). If the fallback is used, the app
  shows a warning that the model was trained on human transcripts. Either
  way `start_s` is required; a missing column is named in the error.
- **Encoder:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  (384-dim multilingual embeddings; downloads from Hugging Face on first run).
- **Classifier:** logistic regression (`class_weight='balanced'`, `max_iter=1000`),
  trained on **human labels** from 3 episodes (0205, 0206, 0207 — 504 clips) of
  the 591-clip project dataset. Episode 0208 was held out as the test episode
  and was never used in training. Train accuracy 0.708.
- **Weights:** `model/model.npz` (`coef_`, `intercept_`, `classes_`, encoder name),
  produced by `train_model.py`. The app loads the encoder and weights once
  (`st.cache_resource`) and predicts with the stored coefficients.
- **Labels:** 12 emotions — sad, happy, disgust, surprise, fear, anger,
  contempt, sarcastic, neutral, excited, sympathetic, hopeful. (Only 11 appear
  in the 3 training episodes; `sympathetic` has no training examples.)
- Predictions are **text-only** (no audio features) — a baseline, not ground truth.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a CSV with at least the columns
`start_s` and `human_transcript` (or `transcript` as a fallback). The app shows
a per-clip emotion table (downloadable as CSV), an emotion-distribution chart,
a 5-minute-bin emotion-share trend graph, and a per-clip emotion timeline.

## Held-out test (episode 0208, 87 clips, never trained on)

Retested 2026-12-06 after the human-transcript retrain, with the model
loaded once (`st.cache_resource`) and a progress bar during prediction:

| Input column | Accuracy | Macro-F1 | UAR | Time (incl. encoder load) |
|---|---|---|---|---|
| `human_transcript` (trained on this) | 0.184 | **0.121** | **0.151** | 14.4 s |
| `transcript` (Whisper fallback) | 0.161 | 0.112 | 0.153 | 11.6 s |

Well under the 2-minute budget for ~150 clips (87 clips take ~14 s cold,
including the one-off encoder load). The scores are honestly low: the model
over-predicts `surprise` (50/87 predicted vs 9 true) and 0208's label mix
differs from training (much more sarcastic/excited). This is a text-only
baseline, not ground truth — see the report for the full discussion.

## Deploy to Streamlit Community Cloud

1. Push this folder to a **public or private GitHub repo** (see the note below
   on what must NOT be in the repo).
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch,
   and `app.py` as the main file.
3. Streamlit Cloud installs `requirements.txt` automatically. On first run it
   downloads the MiniLM encoder weights from Hugging Face (~120 MB) and loads
   `model/model.npz` from the repo — the first load takes ~1 minute; later
   runs are cached.
4. No secrets or environment variables are needed. If the app is slow on the
   free tier, that is the encoder loading, not an error.

## What is NOT in this repo

No project data, audio, or labels are included — no CSVs, no `.mp3`/audio
files, no transcripts, and no human/LLM labels. Only code (`app.py`,
`train_model.py`), `requirements.txt`, this README, and the trained model
weights (`model/model.npz`, ~18 KB) are here. To retrain, run
`train_model.py` against the private project CSVs (it trains on episodes
0205+0206+0207 only; 0208 stays held out).
