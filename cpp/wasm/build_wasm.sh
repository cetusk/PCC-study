#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${1:-$ROOT/web/wasm}"
mkdir -p "$OUT_DIR"

em++ -O3 -std=c++17 -fwrapv -ffp-contract=off \
  -DPCC3_NO_ZSTD -DPCC3_NO_LAS_STREAM -DPCC3_SINGLE_THREAD \
  -I"$ROOT/cpp/include" \
  "$ROOT/cpp/wasm/pcc4_wasm.cpp" \
  "$ROOT/cpp/wasm/las_wasm.cpp" \
  "$ROOT/cpp/src/frame.cpp" \
  "$ROOT/cpp/src/grid.cpp" \
  "$ROOT/cpp/src/normalize.cpp" \
  -s MODULARIZE=1 \
  -s EXPORT_NAME="createPcc4Wasm" \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s INITIAL_MEMORY=67108864 \
  -s MAXIMUM_MEMORY=1073741824 \
  -s STACK_SIZE=8388608 \
  -s FORCE_FILESYSTEM=1 \
  -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","UTF8ToString","HEAPU8","HEAPF32"]' \
  -s ENVIRONMENT='web,worker,node' \
  -o "$OUT_DIR/pcc4_wasm.js"

ls -lh "$OUT_DIR/pcc4_wasm.js" "$OUT_DIR/pcc4_wasm.wasm"
