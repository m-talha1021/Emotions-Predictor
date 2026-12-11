#!/bin/bash
# Reassemble the int8 ONNX model from its git-friendly parts.
# The model is 118 MB, over GitHub's 100 MB file limit, so it is stored as
# two ~59 MB chunks and joined here during the Vercel build.
set -e
cd "$(dirname "$0")"
OUT="api/model/model-int8.onnx"
if [ -f "$OUT" ]; then
  echo "model already present, skipping reassembly"
  exit 0
fi
cat api/model/model-int8.onnx.part-00 api/model/model-int8.onnx.part-01 > "$OUT"
echo "reassembled $OUT ($(du -h "$OUT" | cut -f1))"
# sanity: must be a valid ONNX file (starts with protobuf magic is hard to
# check in shell, so just confirm the size is sane)
SIZE=$(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT")
if [ "$SIZE" -lt 100000000 ]; then
  echo "ERROR: reassembled model too small ($SIZE bytes)" >&2
  exit 1
fi
echo "model OK ($SIZE bytes)"
