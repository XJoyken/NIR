#!/usr/bin/env bash
set -euo pipefail

# Synchronize NIRDecisionEngine plugin (and optionally all offline Whisper + NLU v5 + DDM ONNX models)
# from this repository into the user's Unreal Engine 5 project.
#
# Usage:
#   ./scripts/sync_plugin_to_ue.sh [UE_PROJECT_DIR] [--copy-models]
#
# Defaults:
#   UE_PROJECT_DIR = "$HOME/UnrealEngine/Projects/NIR/NIR"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_PLUGIN="$REPO_ROOT/plugins/NIRDecisionEngine"
SRC_MODELS_ROOT="$REPO_ROOT/code/model-versions"

UE_PROJECT_DIR="$HOME/UnrealEngine/Projects/NIR/NIR"
COPY_MODELS=false

for arg in "$@"; do
    case "$arg" in
        --copy-models)
            COPY_MODELS=true
            ;;
        *)
            UE_PROJECT_DIR="$arg"
            ;;
    esac
done

DST_PLUGIN="$UE_PROJECT_DIR/Plugins/NIRDecisionEngine"

if [[ ! -d "$SRC_PLUGIN" ]]; then
    echo "[ERROR] Source plugin not found: $SRC_PLUGIN" >&2
    exit 1
fi

if [[ ! -d "$UE_PROJECT_DIR" ]]; then
    echo "[ERROR] UE project directory not found: $UE_PROJECT_DIR" >&2
    echo "Pass the path explicitly: ./scripts/sync_plugin_to_ue.sh /path/to/UE/Project [--copy-models]" >&2
    exit 1
fi

mkdir -p "$DST_PLUGIN"

echo "[NIR Sync] Syncing plugin (with whisper.cpp + ONNX Runtime native libs):"
echo "  From: $SRC_PLUGIN"
echo "  To:   $DST_PLUGIN"

rsync -av --delete \
    --exclude '.DS_Store' \
    --exclude 'Intermediate/' \
    --exclude 'Binaries/' \
    --exclude 'Tests/test_sync.exe' \
    "$SRC_PLUGIN/" "$DST_PLUGIN/"

if [[ "$COPY_MODELS" == "true" ]]; then
    DST_WHISPER_DIR="$UE_PROJECT_DIR/Content/NIR/Whisper"
    DST_NLU_DIR="$UE_PROJECT_DIR/Content/NIR/Models/v5"
    DST_DDM_DIR="$UE_PROJECT_DIR/Content/NIR/Models/ddm"
    mkdir -p "$DST_WHISPER_DIR" "$DST_NLU_DIR" "$DST_DDM_DIR"

    echo "[NIR Sync] Copying Whisper & Silero VAD models -> $DST_WHISPER_DIR"
    for f in ggml-base.bin ggml-silero-v5.1.2.bin; do
        if [[ -f "$SRC_MODELS_ROOT/whisper/$f" ]]; then
            rsync -av "$SRC_MODELS_ROOT/whisper/$f" "$DST_WHISPER_DIR/$f"
        else
            echo "  [Skip] $f not found"
        fi
    done

    echo "[NIR Sync] Copying NLU v5 INT8 ONNX & WordPiece vocabs -> $DST_NLU_DIR"
    for f in nir_nlu_ru_int8.onnx vocab_ru.txt nir_nlu_en_int8.onnx vocab_en.txt; do
        if [[ -f "$SRC_MODELS_ROOT/v5/$f" ]]; then
            rsync -av "$SRC_MODELS_ROOT/v5/$f" "$DST_NLU_DIR/$f"
        else
            echo "  [Skip] $f not found"
        fi
    done

    echo "[NIR Sync] Copying DDM Unrolled INT8 ONNX -> $DST_DDM_DIR"
    if [[ -f "$SRC_MODELS_ROOT/ddm/nir_diffuser_unrolled_int8.onnx" ]]; then
        rsync -av "$SRC_MODELS_ROOT/ddm/nir_diffuser_unrolled_int8.onnx" "$DST_DDM_DIR/nir_diffuser_unrolled_int8.onnx"
    else
        echo "  [Skip] nir_diffuser_unrolled_int8.onnx not found"
    fi
fi

echo "[NIR Sync] Done! Rebuild the project in Rider/Xcode (100% offline in-engine ONNX, no server needed)."
