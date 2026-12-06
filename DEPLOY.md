# Deploy the Streamlit app (Task 5) — Streamlit Community Cloud

Do this on Muhammad's GitHub / Streamlit account. No project data is in
this package — only code, requirements, docs, and `model/model.npz`.

## 1. Push to GitHub

1. Create a **new public GitHub repo**, e.g. `studyque-phase2-streamlit`
   (any name is fine; do NOT reuse the StudyQue repo).
2. Upload the contents of this zip to the repo root, keeping the layout:
   - `app.py`
   - `train_model.py`
   - `requirements.txt`
   - `README.md`
   - `DEPLOY.md` (this file)
   - `model/model.npz`
3. Check the repo contains **no CSVs, no audio (.mp3), no transcripts,
   no labels** — only the files above.

## 2. Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io and sign in (with GitHub).
2. Click **Create app** → **Use existing repo**.
3. Pick the repo, branch `main`, and main file path `app.py`.
4. Click **Deploy**. Streamlit installs `requirements.txt` automatically.
5. First load takes ~1 minute: it downloads the MiniLM encoder from
   Hugging Face (~120 MB) and loads `model/model.npz`. Later loads are cached.
6. Copy the public link, e.g.
   `https://<app-name>.streamlit.app` — that is the link for the report
   and the viva. Test it: upload a CSV with `start_s` + `human_transcript`
   (or `transcript`) and check predictions, the 5-minute trend graph, and
   the per-clip timeline all appear.

## 3. What the app needs (for the viva demo)

- A test CSV that was **not** used in training — e.g. a held-out episode
  with `start_s` and `human_transcript`. Do NOT upload project CSVs to the
  public repo; upload the test CSV only through the app's file uploader
  during the demo.
- The app must show: per-clip predictions (downloadable CSV), 5-minute-bin
  trend graph, per-clip timeline, progress bar, model loaded once.
- Held-out test on episode 0208 (87 clips): macro-F1 0.121, UAR 0.151,
  ~14 s including encoder load — well under the 2-minute budget.

## Troubleshooting

- **"Model file not found"**: `model/model.npz` is missing from the repo —
  re-upload it (it is ~18 KB).
- **Slow first load**: normal — the encoder downloads once, then it is cached.
- **"Missing required column(s)"**: the uploaded CSV needs `start_s` plus
  `human_transcript` or `transcript`; the error names the missing column.
