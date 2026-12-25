#!/usr/bin/env bash
# Re-download the three open-source public production KV-cache traces used in Section 5.5 (Figure 13):
#   1. Mooncake-Conv  (conversation_trace.jsonl) : Moonshot AI Kimi FAST'25 online conversation trace
#   2. Mooncake-Agent (toolagent_trace.jsonl)    : Moonshot AI Kimi FAST'25 online tool & agent trace
#   3. Bailian-Coder  (qwen_coder_blksz_16.jsonl): Alibaba Cloud Qwen-Bailian USENIX ATC'25 online code trace

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRACE_DIR="${1:-$REPO_ROOT/traces}"
mkdir -p "$TRACE_DIR"

MOONCAKE_BASE="https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces"
BAILIAN_BASE="https://raw.githubusercontent.com/SJTU-IPADS/KVCache-in-the-Wild/main/traces"

echo "[1/3] Downloading Mooncake-Conv (conversation_trace.jsonl)..."
curl -fL "$MOONCAKE_BASE/conversation_trace.jsonl" -o "$TRACE_DIR/conversation_trace.jsonl"

echo "[2/3] Downloading Mooncake-Agent (toolagent_trace.jsonl)..."
curl -fL "$MOONCAKE_BASE/toolagent_trace.jsonl" -o "$TRACE_DIR/toolagent_trace.jsonl"

echo "[3/3] Downloading Bailian-Coder (qwen_coder_blksz_16.jsonl)..."
if ! curl -fsSL "$BAILIAN_BASE/qwen_coder_blksz_16.jsonl" -o "$TRACE_DIR/qwen_coder_blksz_16.jsonl"; then
    curl -fL "$BAILIAN_BASE/qwen_coder_blksz_16.jsonl.gz" | gunzip > "$TRACE_DIR/qwen_coder_blksz_16.jsonl"
fi

echo "Public traces ready in $TRACE_DIR:"
ls -lh "$TRACE_DIR"/*.jsonl
