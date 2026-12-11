#!/bin/bash
# Vercel build step for the Flask emotion predictor.
# 1. Download the MiniLM tokenizer from the public Hugging Face model repo
#    (too big to push through the API).
# 2. Reassemble the int8 ONNX model from its git-friendly parts.
#    The model is 118 MB, over GitHub's 100 MB file limit, so it is stored
#    as two ~59 MB chunks uploaded to api/model/ via the GitHub web UI.
set -e
cd "$(dirname "$0")"
MODEL_DIR="api/model"
HF="https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main"

if [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
  echo "downloading tokenizer.json from Hugging Face..."
  curl -sL --max-time 120 -o "$MODEL_DIR/tokenizer.json" "$HF/tokenizer.json"
fi
if [ ! -s "$MODEL_DIR/tokenizer.json" ]; then
  echo "ERROR: tokenizer.json download failed" >&2
  exit 1
fi

OUT="$MODEL_DIR/model-int8.onnx"
if [ -f "$OUT" ]; then
  echo "model already present, skipping reassembly"
  exit 0
fi
if [ ! -f "$MODEL_DIR/model-int8.onnx.part-00" ] || [ ! -f "$MODEL_DIR/model-int8.onnx.part-01" ]; then
  echo "ERROR: model parts missing. Upload model-int8.onnx.part-00 and .part-01 to api/model/ (GitHub web UI)." >&2
  exit 1
fi
cat "$MODEL_DIR/model-int8.onnx.part-00" "$MODEL_DIR/model-int8.onnx.part-01" > "$OUT"
echo "reassembled $OUT ($(du -h "$OUT" | cut -f1))"
SIZE=$(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT")
if [ "$SIZE" -lt 100000000 ]; then
  echo "ERROR: reassembled model too small ($SIZE bytes)" >&2
  exit 1
fi
echo "model OK ($SIZE bytes)"
