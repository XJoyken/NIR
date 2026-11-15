#!/bin/sh
# Downloads the REAL whisper.cpp v1.8.5 headers (must match the bundled libwhisper binaries).
cd "$(dirname "$0")" || exit 1
mkdir -p include_real && cd include_real || exit 1
BASE=https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.8.5
curl -fL -o whisper.h "$BASE/include/whisper.h"
for f in ggml.h ggml-cpu.h ggml-backend.h ggml-alloc.h; do
  curl -fL -o "$f" "$BASE/ggml/include/$f"
done
ls -la
