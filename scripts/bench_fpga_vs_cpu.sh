#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <bitmamba_bin> <model.bin> <prompt_text> [fpga_weights.bin]"
  exit 1
fi

BIN="$1"
MODEL="$2"
PROMPT="$3"
FPGA_WEIGHTS="${4:-}"

SEED=1234
TEMP=0.0
PENALTY=1.0
MIN_P=0.0
TOP_P=1.0
TOP_K=1
MAX_TOKENS=128
OUT_MODE=bench

mkdir -p bench_logs
CPU_LOG="bench_logs/cpu_$(date +%Y%m%d_%H%M%S).log"
FPGA_LOG="bench_logs/fpga_$(date +%Y%m%d_%H%M%S).log"

echo "[bench] Running CPU baseline..."
"$BIN" --profile --seed "$SEED" "$MODEL" "$PROMPT" tokenizer \
  "$TEMP" "$PENALTY" "$MIN_P" "$TOP_P" "$TOP_K" "$MAX_TOKENS" "$OUT_MODE" \
  2>&1 | tee "$CPU_LOG"

if [ -n "$FPGA_WEIGHTS" ]; then
  echo "[bench] Running FPGA offload..."
  "$BIN" --profile --seed "$SEED" --fpga "$FPGA_WEIGHTS" "$MODEL" "$PROMPT" tokenizer \
    "$TEMP" "$PENALTY" "$MIN_P" "$TOP_P" "$TOP_K" "$MAX_TOKENS" "$OUT_MODE" \
    2>&1 | tee "$FPGA_LOG"
else
  echo "[bench] FPGA weights not provided; skipping FPGA run"
fi

echo "[bench] CPU log:  $CPU_LOG"
if [ -n "$FPGA_WEIGHTS" ]; then
  echo "[bench] FPGA log: $FPGA_LOG"
fi

echo "[bench] Token/sec summary lines"
grep -Ei "tok/s|tokens/s|tokens per second" "$CPU_LOG" || true
if [ -n "$FPGA_WEIGHTS" ]; then
  grep -Ei "tok/s|tokens/s|tokens per second" "$FPGA_LOG" || true
fi
