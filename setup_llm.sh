#!/usr/bin/env bash
# setup_llm.sh — give Sentinel a real voice: SmolLM2-360M-Instruct (Apache 2.0, commercial use OK)
# running on llama.cpp. Sentinel's lookups (CVEs, exploits, dictionary) supply the facts;
# SmolLM2 writes the reply in plain English. Works on a laptop or a Raspberry Pi 5.
#
#   ./setup_llm.sh            build llama.cpp + download the model into llm/
#   ./setup_llm.sh --chat     ...then start Sentinel chat with the LLM voice
# Needs: git, cmake, a C/C++ compiler, curl  (Debian/Pi: sudo apt install -y git cmake build-essential curl)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p llm
if [ ! -x llm/llama.cpp/build/bin/llama-completion ]; then
    [ -d llm/llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp llm/llama.cpp
    cmake -S llm/llama.cpp -B llm/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
    cmake --build llm/llama.cpp/build -j"$(nproc)" --target llama-completion
fi
MODEL=llm/smollm2-360m-instruct-q8_0.gguf
[ -s "$MODEL" ] || curl -fL -o "$MODEL" \
    https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
echo "SLM_LLM_BIN=$PWD/llm/llama.cpp/build/bin/llama-completion"
echo "SLM_LLM_MODEL=$PWD/$MODEL"
if [ "${1:-}" = "--chat" ]; then
    BIN="${SENTINEL_BIN:-./sentinel}"
    SLM_LLM_BIN="$PWD/llm/llama.cpp/build/bin/llama-completion" SLM_LLM_MODEL="$PWD/$MODEL" exec "$BIN" --chat
fi
